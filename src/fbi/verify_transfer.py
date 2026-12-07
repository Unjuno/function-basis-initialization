"""Independent selection/aggregation audit of transfer-v001; shared forward evaluators."""
from __future__ import annotations
import argparse,csv,itertools,json,math,statistics as st
from collections import Counter,defaultdict
from pathlib import Path
import numpy as np
from . import transfer as t
from . import dag_search as b
from . import search_v002 as s
from .benchmark import digest
def load(p):return json.loads(p.read_text())
def err(y):return [float(np.sqrt(np.mean(y*y))),float(np.max(abs(y)))]
def good(v,h):return all(a<=c for a,c in zip(v,h))
def pick(rs,ids,h):
    def risk(i):return max(a/c for a,c in zip(rs[i]['val'],h))
    fs=[i for i in ids if risk(i)<=1.]
    return min(fs,key=lambda i:(rs[i]['slots'],risk(i),i)) if fs else min(ids,key=lambda i:(risk(i),rs[i]['slots'],i))
def audit(out):
    q=load(out/'config.json');lib=load(out/'library.json');ts=load(out/'manifest.json')
    fr=load(out/'freeze.json');su=load(out/'summary.json');sel=load(out/'selected.json');th=q['threshold']
    assert fr['source']==t.source()
    assert fr['config_digest']==digest(q) and fr['library_digest']==digest(lib) and fr['manifest_digest']==digest(ts) and fr['selected_digest']==digest(sel)
    assert fr['environment_sha256']==t.sha(out/'environment.json')
    assert len(ts)==len({tuple(z['identity']) for z in ts})==100
    assert len(lib)==13 and sum(z['wire_control'] is not None for z in lib)==7
    for name,h in {**fr['files'],**fr['batch_hashes']}.items():assert t.sha(out/name)==h
    assert set(fr['files'])=={z['id']+'.json' for z in ts}
    assert load(out/'library_selected.json')==[z for z in sel if z['kind']=='library']
    for z in lib:
        g=b.graph_tuple(z['original']);a=b.graph_tuple(z['activation_control'])
        assert b.canon(g)!=b.canon(a) and b.slots(g)==b.slots(a)==z['slots']
        assert tuple(p for _,p in g[0])==tuple(p for _,p in a[0]) and g[1]==a[1]
        assert sorted(k for k,_ in g[0])==sorted(k for k,_ in a[0])
        if z['wire_control']:
            w=b.graph_tuple(z['wire_control'])
            assert b.canon(w)!=b.canon(g) and t.degrees(w)==t.degrees(g) and w[1].count(0)==g[1].count(0)
            assert tuple((k,len(p)) for k,p in g[0])==tuple((k,len(p)) for k,p in w[0]) and len(g[1])==len(w[1])
    rows=list(csv.DictReader((out/'selected_metrics.csv').open()))
    ix={(r['task'],r['kind'],r['label']):r for r in rows}
    zi={(r['task'],r['kind'],r['label']):r for r in sel}
    assert len(ix)==len(rows)==len(zi)==len(sel)==5900 and set(ix)==set(zi)
    pairs=list(itertools.combinations_with_replacement(range(4),2));eligible={z['id'] for z in lib if z['wire_control'] is not None}
    n=0;statuses=Counter();task_ids={r['id']:r for r in ts};diag=defaultdict(Counter)
    for task in ts:
        tid=task['id'];d=s.observed(task,q,True);r=load(out/(tid+'.json'));assert r['task']==tid
        fits=r['fits'];assert len(fits)==159
        expected={(m,z['id'],rep) for z in lib for m in t.METHODS if z[m] is not None for rep in q['replicates']}|{(m,i,rep) for m in t.PRODUCTS for i in range(10) for rep in q['replicates']}
        assert len(expected)==len(fits) and {(z['mode'],z['id'],z['rep']) for z in fits}==expected
        n+=len(fits)
        for z in fits:
            p=np.array(z['p']);assert len(p)==z['slots'] and np.all(np.isfinite(p)) and np.all(abs(p)<=q['bound']+1e-10)
            assert z['nfev']<=q['max_nfev'] and z['nfev']>=1 and z['status'] in (0,1,2,3,4)
            statuses[str(z['status'])]+=1
            if z['mode'] in t.METHODS:
                g=b.graph_tuple(lib[z['id']][z['mode']]);assert z['slots']==b.slots(g)
            else:assert z['slots']==7
            np.testing.assert_allclose(err(t.pred(z,lib,d['x'])-d['y']),z['train'],rtol=1e-12,atol=1e-14)
            np.testing.assert_allclose(err(t.pred(z,lib,d['xv'])-d['yv']),z['val'],rtol=1e-12,atol=1e-14)
        pools={m:[i for i,z in enumerate(fits) if z['mode']==m] for m in t.METHODS+t.PRODUCTS}
        pools['original_wire_subset']=[i for i in pools['original'] if fits[i]['id'] in eligible]
        assert [len(pools[m]) for m in ('original','activation_control','wire_control','product','additive','original_wire_subset')]==[39,39,21,30,30,21]
        for kind,choices in [('library',r['library_choices']),('per_graph',r['per_graph_choices'])]:
            if kind=='library':expected_pools=pools
            else:expected_pools={m+':'+str(j):[i for i in p if fits[i]['id']==j] for m,p in pools.items() if m!='original_wire_subset' for j in sorted({fits[i]['id'] for i in p})}
            assert set(choices)==set(expected_pools)
            for label,pool in expected_pools.items():
                j=pick(fits,pool,th);assert choices[label]==j
                if kind=='per_graph':assert len(pool)==3
                z=fits[j];rec=zi[tid,kind,label];row=ix[tid,kind,label]
                assert rec['index']==j and all(rec[k]==z[k] for k in z) and rec['validation_pass']==good(z['val'],th)
                e=err(t.pred(z,lib,d['xt'])-d['yt']);o=err(t.pred(z,lib,d['xo'])-d['yo'])
                np.testing.assert_allclose([float(row['test_rmse']),float(row['test_max']),float(row['outer_rmse']),float(row['outer_max'])],e+o,rtol=1e-12,atol=1e-14)
                assert int(row['confirmed'])==int(rec['validation_pass'] and good(e,th))
                assert int(row['outer_confirmed'])==int(rec['validation_pass'] and good(e,th) and good(o,th))
        # Positive-control diagnosis: the exact generating product pair is in the library.
        if task['family'] in ('gated','windowed'):
            fam=task['family'];i=pairs.index((1,2) if fam=='gated' else (1,3))
            rs=[z for z in fits if z['mode']=='product' and z['id']==i]
            feasible=[z for z in rs if good(z['val'],th)]
            diag[fam]['n_tasks']+=1
            diag[fam]['correct_pair_val_feasible_tasks']+=bool(feasible)
            diag[fam]['correct_pair_all_starts_failed_tasks']+=not bool(feasible)
            diag[fam]['correct_pair_feasible_starts']+=len(feasible)
            diag[fam]['correct_pair_total_starts']+=len(rs)
            diag[fam]['correct_pair_nfev_limit']+=sum(z['status']==0 for z in rs)
            chosen=fits[r['library_choices']['product']]
            diag[fam]['selected_correct_pair']+=chosen['id']==i
            diag[fam]['product_library_confirmed']+=int(ix[tid,'library','product']['confirmed'])
    assert n==fr['fits']==15900 and dict(statuses)==su['optimizer_status']
    def contrast(a,c,families,expected):
        gs=[]
        for fam in families:
            gs.append(np.array([int(ix[tid,'library',a]['confirmed'])-int(ix[tid,'library',c]['confirmed']) for tid in sorted(task_ids) if task_ids[tid]['family']==fam]))
        point=st.mean(float(g.mean()) for g in gs);rng=np.random.default_rng(q['bootstrap_seed'])
        boots=[g[rng.integers(len(g),size=(q['bootstrap_replicates'],len(g)))].mean(1) for g in gs]
        ci=np.percentile(np.mean(boots,axis=0),[2.5,97.5])
        np.testing.assert_allclose([point,*ci],[expected['difference'],*expected['ci95']],atol=1e-12)
        return {'difference':point,'ci95':ci.tolist()}
    primary=contrast('original','activation_control',['gated'],su['primary'])
    wire=contrast('original_wire_subset','wire_control',['gated'],su['wire_secondary'])
    prod=contrast('product','additive',['gated','windowed'],su['product_secondary'])
    for fam,groups in su['family'].items():
        for mode,r in groups.items():
            z=[x for x in rows if x['kind']=='library' and x['family']==fam and x['label']==mode]
            assert len(z)==r['n'] and sum(int(x['confirmed']) for x in z)==r['confirmed'] and sum(int(x['outer_confirmed']) for x in z)==r['outer_confirmed']
    for i,groups in su['per_graph'].items():
        for m,r in groups.items():
            z=[x for x in rows if x['kind']=='per_graph' and x['family']=='gated' and x['label']==m+':'+i]
            assert len(z)==r['n'] and sum(int(x['confirmed']) for x in z)==r['confirmed'] and sum(int(x['outer_confirmed']) for x in z)==r['outer_confirmed']
    result={'fits':n,'selected':len(sel),'library_selections':sum(z['kind']=='library' for z in sel),'functions':len(ts),'all_train_validation_predictions_recomputed':True,'all_selected_test_outer_predictions_recomputed':True,'matched_controls_verified':True,'hashes_and_choices_verified':True,'bootstrap_recomputed':True,'primary':primary,'wire':wire,'product':prod,'product_diagnostic':dict(diag)}
    (out/'verification.json').write_text(json.dumps(result,indent=2)+'\n')
    print(json.dumps(result,indent=2))
if __name__=='__main__':
    a=argparse.ArgumentParser();a.add_argument('--out',type=Path,required=True);audit(a.parse_args().out)
