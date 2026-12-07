"""Recompute all stored validation predictions, choices, selected test metrics and primary interval.

Uses the common numerical DAG evaluator but independently aggregates records.
No optimizer is called. All candidate JSON shards are needed for a full audit.
"""
import argparse,csv,hashlib,json,math,statistics as st
from collections import Counter,defaultdict
from pathlib import Path
import numpy as np
from .dag_search import graph_tuple,slots,valid,canon,predict,observed,target
from .benchmark import digest
def load(p):return json.loads(p.read_text())
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def err(y):return [float(np.sqrt(np.mean(y*y))),float(np.max(abs(y)))]
def pick(rs,thr):
    v=[max(z['val'][0]/thr[0],z['val'][1]/thr[1]) for z in rs]
    feasible=[i for i,r in enumerate(rs) if v[i]<=1.]
    if feasible:return sorted(feasible,key=lambda i:(rs[i]['slots'],v[i],i))[0]
    return sorted(range(len(rs)),key=lambda i:(v[i],rs[i]['slots'],i))[0]
def audit(out):
    q=load(out/'holdout'/'config.json');summary=load(out/'summary.json')
    methods=['adaptive','random','template'];thresholds=q['thresholds'];nf=0;physical=0;selection_count=0
    diagnostics=defaultdict(lambda:{'searches':0,'success_val':0,'first_feasible':[],'nodes':Counter(),'slots':Counter(),'status':Counter(),'proposals_local':0,'proposals_global':0,'selected_graphs':Counter(),'selected_slots':Counter()})
    metrics=list(csv.DictReader((out/'selected_metrics.csv').open()))
    ix={(r['task'],r['method'],int(r['rep']),int(r['threshold'])):r for r in metrics}
    assert len(ix)==len(metrics)==1440
    primary={};cohort_ids=set();dev_rates={};all_tasks=[]
    for split in ('development','holdout'):
        p=out/split;f=load(p/'freeze.json');ts=load(p/'manifest.json');selected=load(p/'selected.json')
        assert digest(ts)==f['manifest_digest'] and digest(q)==f['config_digest'] and digest(selected)==f['selected_digest']
        assert sha(p/'environment.json')==f['environment_sha256']
        for n,h in {**f['files'],**f['batch_hashes']}.items():assert sha(p/n)==h
        assert {t['id'].replace(':','_')+'.json' for t in ts}==set(f['files'])
        for t in ts:
            assert tuple(t['identity']) not in cohort_ids
            cohort_ids.add(tuple(t['identity']));all_tasks.append(t)
        sel={(z['task'],z['method'],z['rep'],z['threshold']):z for z in selected}
        assert len(sel)==len(selected)==len(ts)*2*3*3
        for t in ts:
            r=load(p/(t['id'].replace(':','_')+'.json'));assert r['task']==t['id']
            d=observed(t,q,split=='holdout')
            searches={(a['method'],a['rep']):a for a in r['searches']}
            assert set(searches)=={(m,rep) for m in methods for rep in q['replicates']}
            for rep in q['replicates']:
                assert all(searches[m,rep]['fits'][:10]==searches['adaptive',rep]['fits'][:10] for m in methods)
            for (m,rep),s in searches.items():
                rs=s['fits'];nf+=len(rs);physical+=len(rs) if m=='adaptive' else len(rs)-10
                assert len(rs)==q['fit_budget']==len({graph_tuple(z['g']) for z in rs})
                assert s['nfev']==sum(z['nfev'] for z in rs) and s['njev']==sum(z['njev'] for z in rs)
                for i,z in enumerate(rs):
                    g=graph_tuple(z['g']);v=np.array(z['p'])
                    assert valid(g) and canon(g)==g and len(g[0])<=q['max_nodes']
                    assert len(v)==z['slots']==slots(g)<=q['max_slots'] and np.all(abs(v)<=q['bound']+1e-10)
                    assert 1<=z['nfev']<=q['max_nfev'] and z['status'] in (0,1,2,3,4)
                    np.testing.assert_allclose(err(predict(v,g,d['xv'])-d['yv']),z['val'],rtol=1e-12,atol=1e-14)
                    np.testing.assert_allclose(err(predict(v,g,d['x'])-d['y']),z['train'],rtol=1e-12,atol=1e-14)
                    if z['parent'] is not None:assert m=='adaptive' and 0<=z['parent']<i
                for k,thr in enumerate(thresholds):
                    j=pick(rs,thr);assert j==s['choices'][k]
                    z=rs[j];a=sel[t['id'],m,rep,k];selection_count+=1
                    assert a['index']==j and a['slots']==z['slots'] and a['p']==z['p'] and a['g']==z['g'] and a['val']==z['val']
                    vp=all(v<=h for v,h in zip(z['val'],thr));assert a['val_pass']==vp
                    if split=='development' and k==1:dev_rates[t['id'],m,rep]=int(vp)
                    if split=='holdout':
                        row=ix[t['id'],m,rep,k];g=graph_tuple(z['g']);p0=np.array(z['p'])
                        et=err(predict(p0,g,d['xt'])-d['yt']);eo=err(predict(p0,g,d['xo'])-d['yo'])
                        np.testing.assert_allclose([float(row['test_rmse']),float(row['test_max'])],et,rtol=1e-12,atol=1e-14)
                        np.testing.assert_allclose([float(row['outer_rmse']),float(row['outer_max'])],eo,rtol=1e-12,atol=1e-14)
                        keep=abs(d['xt']-t['center'])>.002 if t['family']=='relu' else np.ones(len(d['xt']),bool)
                        td=(target(t,d['xt']+1e-5)-target(t,d['xt']-1e-5))/(2e-5*d['sd'])
                        deriv=float(np.sqrt(np.mean((predict(p0,g,d['xt'],dx=True)[1][keep]-td[keep])**2)))
                        np.testing.assert_allclose(deriv,float(row['derivative_rmse']),rtol=1e-12,atol=1e-14)
                        good=int(vp and all(v<=h for v,h in zip(et,thr)));outer=int(good and all(v<=h for v,h in zip(eo,thr)))
                        assert good==int(row['confirmed']) and outer==int(row['outer_confirmed'])
                        if k==1:
                            primary[t['id'],m,rep]=good
                            for fam in (t['family'],'all'):
                                a0=diagnostics[fam,m];a0['searches']+=1;a0['success_val']+=vp
                                feasible=[i+1 for i,z0 in enumerate(rs) if all(v<=h for v,h in zip(z0['val'],thr))]
                                if feasible:a0['first_feasible'].append(feasible[0])
                                for z0 in rs[10:]:
                                    a0['nodes'][len(z0['g'][0])]+=1;a0['slots'][z0['slots']]+=1;a0['status'][z0['status']]+=1
                                    if z0['parent'] is None:a0['proposals_global']+=1
                                    else:a0['proposals_local']+=1
                                a0['selected_graphs'][json.dumps(z['g'],separators=(',',':'))]+=good
                                if good:a0['selected_slots'][z['slots']]+=1
    assert nf==23040 and physical==18240 and selection_count==2160 and len(cohort_ids)==120
    dev={m:st.mean(v for (t,k,r),v in dev_rates.items() if k==m) for m in methods}
    assert dev==summary['development']['validation_success']
    base=max(('template','random'),key=lambda m:(dev[m],m=='template'));assert base==summary['control']
    gs=[]
    for fam in q['families']:
        gs.append(np.array([st.mean(primary[t['id'],'adaptive',r]-primary[t['id'],base,r] for r in q['replicates']) for t in all_tasks if t['split']=='holdout' and t['family']==fam]))
    point=st.mean(float(g.mean()) for g in gs)
    r=np.random.default_rng(q['bootstrap_seed']);samples=[g[r.integers(len(g),size=(q['bootstrap_replicates'],len(g)))].mean(1) for g in gs]
    ci=np.percentile(np.mean(samples,axis=0),[2.5,97.5])
    np.testing.assert_allclose([point,*ci],[summary['primary']['difference'],*summary['primary']['ci95']],atol=1e-12)
    for k in range(3):
        for m in methods:
            a=[r for r in metrics if r['method']==m and int(r['threshold'])==k];b=summary['methods'][f'{k}:{m}']
            assert sum(int(r['confirmed']) for r in a)==b['confirmed'] and sum(int(r['outer_confirmed']) for r in a)==b['outer_confirmed']
    dg={}
    for (f,m),v in sorted(diagnostics.items()):
        v['median_first_feasible_attempt']=float(np.median(v['first_feasible'])) if v['first_feasible'] else None
        del v['first_feasible'];v['selected_graphs']={k:n for k,n in v['selected_graphs'].most_common() if n}
        dg[f+':'+m]=v
    (out/'diagnostics.json').write_text(json.dumps(dg,indent=2)+'\n')
    result={'logical_fits':nf,'physical_fits':physical,'independent_functions':len(cohort_ids),'selected_records':selection_count,'holdout_test_rows':len(metrics),'all_fit_train_validation_recomputed':True,'all_selected_test_outer_derivative_recomputed':True,'hashes_and_selection_verified':True,'primary_bootstrap_recomputed':True,'primary_difference':point,'ci95':ci.tolist()}
    (out/'verification.json').write_text(json.dumps(result,indent=2)+'\n');print(json.dumps(result,indent=2))
    for f in ('all','windowed','phase_modulated'):
        for m in methods:
            v=dg[f+':'+m];print(f,m,'nodes',dict(v['nodes']),'val',v['success_val'],'first feasible median',v['median_first_feasible_attempt'],'status0',v['status'][0],'local',v['proposals_local'],'global',v['proposals_global'],'selected slots',dict(v['selected_slots']))
if __name__=='__main__':
    a=argparse.ArgumentParser();a.add_argument('--out',type=Path,required=True);audit(a.parse_args().out)
