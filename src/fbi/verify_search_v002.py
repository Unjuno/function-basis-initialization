"""Audit v002 without re-running any optimizer. All original task shards required."""
import argparse,csv,hashlib,json,math,statistics as st
from pathlib import Path
from collections import Counter,defaultdict
import numpy as np
from . import search_v002 as s
from . import dag_search as b
from .benchmark import digest

def load(p):return json.loads(p.read_text())
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def err(v):return [float(np.sqrt(np.mean(v*v))),float(np.max(abs(v)))]
def choose(rs,h):
    risk=[max(z['val'][0]/h[0],z['val'][1]/h[1]) for z in rs]
    good=[i for i,v in enumerate(risk) if v<=1.]
    if good:return min(good,key=lambda i:(rs[i]['slots'],risk[i],i))
    return min(range(len(rs)),key=lambda i:(risk[i],rs[i]['slots'],i))
def audit(out):
    q=load(out/'holdout'/'config.json');su=load(out/'summary.json');methods=s.METHODS;refs=s.REFS
    rows=list(csv.DictReader((out/'selected_metrics.csv').open()))
    ix={(z['task'],z['method'],int(z['rep']),int(z['threshold'])):z for z in rows}
    assert len(ix)==len(rows)==2880
    nf=0;physical=0;linear=0;ns=0;ids=set();dev={};ts_all=[];diag=defaultdict(lambda:{'nodes':Counter(),'local':0,'global':0,'statuses':Counter(),'validation_feasible':0})
    successes=[];template_set=set(b.templates(q))
    for split in ('development','holdout'):
        p=out/split;fr=load(p/'freeze.json');ts=load(p/'manifest.json');sel=load(p/'selected.json')
        assert fr['source']==s.source() and fr['config_digest']==digest(q) and digest(ts)==fr['manifest_digest'] and digest(sel)==fr['selected_digest']
        assert sha(p/'environment.json')==fr['environment_sha256']
        for n,h in {**fr['files'],**fr['batch_hashes']}.items():assert sha(p/n)==h
        assert set(fr['files'])=={t['id'].replace(':','_')+'.json' for t in ts}
        zix={(z['task'],z['method'],z['rep'],z['threshold']):z for z in sel}
        assert len(zix)==len(sel)==len(ts)*(len(methods)*2+len(refs))*3
        for t in ts:
            assert tuple(t['identity']) not in ids;ids.add(tuple(t['identity']));ts_all.append(t)
            r=load(p/(t['id'].replace(':','_')+'.json'));assert r['task']==t['id']
            d=s.observed(t,q,split=='holdout')
            searches={(z['method'],z['rep']):z for z in r['searches']}
            assert set(searches)=={(m,k) for m in methods for k in q['replicates']}
            for rep in q['replicates']:
                assert all(searches[m,rep]['fits'][:10]==searches[methods[0],rep]['fits'][:10] for m in methods)
            for (m,rep),v in searches.items():
                a=v['fits'];nf+=len(a);physical+=len(a) if m==methods[0] else len(a)-10
                assert len(a)==len({b.graph_tuple(z['g']) for z in a})==q['fit_budget']
                if m!='unstrat_adaptive':
                    assert Counter(len(z['g'][0]) for z in a[10:])==Counter({int(k):v for k,v in q['quota'].items()})
                assert sum(z['nfev'] for z in a)==v['nfev'] and sum(z['njev'] for z in a)==v['njev']
                for i,z in enumerate(a):
                    g=b.graph_tuple(z['g']);w=np.asarray(z['p'])
                    assert b.allowed(g,q)==g and len(w)==z['slots']==b.slots(g) and np.all(abs(w)<=q['bound']+1e-10)
                    assert 1<=z['nfev']<=q['max_nfev'] and z['status'] in (0,1,2,3,4)
                    np.testing.assert_allclose(err(b.predict(w,g,d['x'])-d['y']),z['train'],rtol=1e-12,atol=1e-14)
                    np.testing.assert_allclose(err(b.predict(w,g,d['xv'])-d['yv']),z['val'],rtol=1e-12,atol=1e-14)
                    if z['parent'] is not None:assert m in ('strat_adaptive','unstrat_adaptive') and z['parent']<i
                    if split=='holdout' and i>=10:
                        for f in (t['family'],'all'):
                            di=diag[f,m];di['nodes'][len(g[0])]+=1;di['statuses'][z['status']]+=1
                            di['local' if z['parent'] is not None else 'global']+=1
                            di['validation_feasible']+=int(all(x<=y for x,y in zip(z['val'],q['thresholds'][1])))
                for k,h in enumerate(q['thresholds']):
                    j=choose(a,h);assert j==v['choices'][k];z=a[j];rec=zix[t['id'],m,rep,k];ns+=1
                    assert rec['index']==j and rec['g']==z['g'] and rec['p']==z['p'] and rec['slots']==z['slots'] and rec['val']==z['val']
                    vp=all(x<=y for x,y in zip(z['val'],h));assert vp==rec['val_pass']
                    if split=='development':dev[t['id'],m,rep,k]=vp
                    else:
                        row=ix[t['id'],m,rep,k];g=b.graph_tuple(z['g']);w=np.asarray(z['p'])
                        et=err(b.predict(w,g,d['xt'])-d['yt']);eo=err(b.predict(w,g,d['xo'])-d['yo'])
                        np.testing.assert_allclose([float(row['test_rmse']),float(row['test_max'])],et,rtol=1e-12,atol=1e-14)
                        np.testing.assert_allclose([float(row['outer_rmse']),float(row['outer_max'])],eo,rtol=1e-12,atol=1e-14)
                        good=int(vp and all(x<=y for x,y in zip(et,h)));outer=int(good and all(x<=y for x,y in zip(eo,h)))
                        assert good==int(row['confirmed']) and outer==int(row['outer_confirmed'])
                        if k==su['primary_threshold'] and good and t['family']=='gated':
                            successes.append({'task':t['id'],'method':m,'rep':rep,'slots':z['slots'],'graph':z['g'],'parameters':z['p'],'in_template_pool':g in template_set,'test_rmse':et[0],'test_max':et[1],'outer_rmse':eo[0],'outer_max':eo[1]})
            assert set(r['references'])==set(refs)
            for m,v in r['references'].items():
                a=v['fits'];linear+=len(a);assert len(a)==q['max_slots']
                for n,z in enumerate(a,1):
                    assert z['slots']==len(z['p'])==n
                    np.testing.assert_allclose(err(s.matrix(m,n,d['xv'],q)@np.array(z['p'])-d['yv']),z['val'],rtol=1e-12,atol=1e-14)
                for k,h in enumerate(q['thresholds']):
                    j=choose(a,h);assert j==v['choices'][k];z=a[j];rec=zix[t['id'],m,-1,k];ns+=1
                    assert rec['index']==j and rec['p']==z['p'] and rec['slots']==z['slots'] and rec['val']==z['val']
                    vp=all(x<=y for x,y in zip(z['val'],h));assert vp==rec['val_pass']
                    if split=='development':dev[t['id'],m,-1,k]=vp
                    else:
                        row=ix[t['id'],m,-1,k];w=np.asarray(z['p']);n=z['slots']
                        et=err(s.matrix(m,n,d['xt'],q)@w-d['yt']);eo=err(s.matrix(m,n,d['xo'],q)@w-d['yo'])
                        np.testing.assert_allclose([float(row['test_rmse']),float(row['test_max']),float(row['outer_rmse']),float(row['outer_max'])],et+eo,rtol=1e-12,atol=1e-14)
                        good=int(vp and all(x<=y for x,y in zip(et,h)));outer=int(good and all(x<=y for x,y in zip(eo,h)))
                        assert good==int(row['confirmed']) and outer==int(row['outer_confirmed'])
    assert nf==30720 and physical==23520 and linear==6720 and ns==4320 and len(ids)==120
    rates={str(k):{m:st.mean(int(v) for (t,z,r,i),v in dev.items() if z==m and i==k) for m in methods+refs} for k in range(3)}
    df=load(out/'development'/'freeze.json');hf=load(out/'holdout'/'freeze.json')
    assert rates==df['validation_success']==su['development']['validation_success']
    controls=[m for m in methods if m!='strat_adaptive'];best={i:max(rates[str(i)][m] for m in controls) for i in range(3)}
    k=q['primary_threshold_index']
    if not .2<=best[k]<=.8:k=min(best,key=lambda i:(abs(best[i]-.5),i!=q['primary_threshold_index'],i))
    ctrl=max(controls,key=lambda m:(rates[str(k)][m],m=='template',m=='strat_random'))
    assert ctrl==df['control']==hf['control']==su['control'] and k==df['primary_threshold']==hf['primary_threshold']==su['primary_threshold']
    assert hf['development_freeze_sha256']==sha(out/'development'/'freeze.json')
    def test(m):
        groups=[]
        for fam in q['families']:
            groups.append(np.array([st.mean(int(ix[t['id'],'strat_adaptive',rep,k]['confirmed'])-int(ix[t['id'],m,rep,k]['confirmed']) for rep in q['replicates']) for t in sorted(ts_all,key=lambda t:t['id']) if t['split']=='holdout' and t['family']==fam]))
        point=st.mean(float(g.mean()) for g in groups);rng=np.random.default_rng(q['bootstrap_seed'])
        draws=[g[rng.integers(len(g),size=(q['bootstrap_replicates'],len(g)))].mean(1) for g in groups]
        ci=np.percentile(np.mean(draws,axis=0),[2.5,97.5])
        ref=su['exploratory'][m]
        np.testing.assert_allclose([point,*ci],[ref['difference'],*ref['ci95']],atol=1e-12)
        return point,ci.tolist()
    point,ci=test(ctrl)
    np.testing.assert_allclose([point,*ci],[su['primary']['difference'],*su['primary']['ci95']],atol=1e-12)
    for m in controls:test(m)
    for i in range(3):
        for m in methods+refs:
            z=[r for r in rows if r['method']==m and int(r['threshold'])==i]
            a=su['methods'][f'{i}:{m}'];assert len(z)==a['n'] and sum(int(r['confirmed']) for r in z)==a['confirmed'] and sum(int(r['outer_confirmed']) for r in z)==a['outer_confirmed']
    # Paired size diagnostic only, no new primary.
    both=[(ix[t['id'],'strat_adaptive',r,k],ix[t['id'],ctrl,r,k]) for t in ts_all if t['split']=='holdout' for r in q['replicates']]
    ds=[int(a['slots'])-int(c['slots']) for a,c in both if int(a['confirmed']) and int(c['confirmed'])]
    diagnostic={'candidate_counts':{f+':'+m:z for (f,m),z in sorted(diag.items())},
        'both_pass_size':{'n':len(ds),'median_difference':st.median(ds) if ds else None,'smaller':sum(v<0 for v in ds),'equal':sum(v==0 for v in ds),'larger':sum(v>0 for v in ds)},
        'gated_success_counts':dict(Counter(r['method'] for r in successes)),
        'gated_outside_template_pool':dict(Counter(r['method'] for r in successes if not r['in_template_pool']))}
    (out/'diagnostics.json').write_text(json.dumps(diagnostic,indent=2)+'\n')
    (out/'gated_successes.json').write_text(json.dumps(successes,indent=2)+'\n')
    v={'logical_fits':nf,'physical_fits':physical,'linear_fits':linear,'selected_records':ns,'test_rows':len(rows),'distinct_functions':len(ids),'all_neural_train_validation_recomputed':True,'all_linear_validation_recomputed':True,'all_selected_predictions_recomputed':True,'quotas_verified':True,'hashes_and_choices_verified':True,'primary_bootstrap_recomputed':True,'primary_difference':point,'ci95':ci}
    (out/'verification.json').write_text(json.dumps(v,indent=2)+'\n');print(json.dumps(v,indent=2))
    for k in ('all','gated'):
        for m in methods:print(k,m,diag[k,m])
    print('paired size',diagnostic['both_pass_size'],'gated successes',diagnostic['gated_success_counts'],'outside template pool',diagnostic['gated_outside_template_pool'])
    for a in successes:
        print(a['task'],a['method'],a['rep'],'slots',a['slots'],'in template',a['in_template_pool'],'graph',a['graph'],'test',a['test_rmse'],'outer',a['outer_rmse'])
if __name__=='__main__':
    a=argparse.ArgumentParser();a.add_argument('--out',type=Path,required=True);audit(a.parse_args().out)
