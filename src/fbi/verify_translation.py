"""Audit frozen selections and all test outputs, plus independently aggregate primary effect."""
import argparse,csv,json,hashlib,math,statistics as st
from pathlib import Path
import numpy as np
from .translation import observed,predict,arms
def verify(p):
    q=json.loads((p/'config.json').read_text());s=json.loads((p/'summary.json').read_text());t=json.loads((p/'manifest.json').read_text())
    fr=json.loads((p/'frozen.json').read_text());receipt=json.loads((p/'freeze_receipt.json').read_text())
    assert receipt['frozen_sha256']==s['freeze_sha256']==hashlib.sha256((p/'frozen.json').read_bytes()).hexdigest()
    assert fr['choices']==receipt['choices']
    ai={a['id']:a for a in arms()};rr=list(csv.DictReader((p/'metrics.csv').open()));ss=list(csv.DictReader((p/'selected.csv').open()))
    ix={(r['task'],r['arm'],int(r['seed']),r['method']):r for r in rr}
    assert len(ix)==len(rr)==6552
    assert set(ix)=={(v['id'],a,seed,m) for v in t for a in ai for seed in q['seeds'] for m in ('fixed','optimized')}
    sel={(r['task'],r['pool'],r['method']):r for r in ss}
    assert len(sel)==len(ss)==147
    def compare(e,r,prefix):
        np.testing.assert_allclose([float(r[prefix+'_nmse']),float(r[prefix+'_max'])],[np.mean(e*e),np.max(abs(e))],rtol=1e-12,atol=1e-14)
    gs={f:[] for f in q['families']};out=[];counts={p:0 for p in ('relu','sin','tanh','gaussian','mixed_allowed')}
    outside={k:0 for k in counts}
    for v,rec in zip(t,fr['records']):
        tid=v['id'];assert rec['task']==tid;d=observed(v,q,True);rs=rec['fits'];c=fr['choices'][tid]
        for r in rs:
            a=ai[r['arm']]
            for method in ('fixed','optimized'):
                z=np.asarray(r[method]);assert np.all(abs(z)<=q['bound']+1e-10)
                row=ix[tid,a['id'],r['seed'],method]
                assert int(row['slots'])==a['slots']
                compare(predict(z,a,d['xv'])-d['yv'],row,'validation')
                compare(predict(z,a,d['xt'])-d['yt'],row,'test')
                compare(predict(z,a,d['xo'])-d['yo'],row,'outer')
        def check(i,method,pool):
            r=rs[i];row=sel[tid,pool,method];base=ix[tid,r['arm'],r['seed'],method]
            assert row['arm']==r['arm'] and int(row['seed'])==r['seed']
            for k in ('test_nmse','test_max','outer_nmse','outer_max'):assert float(row[k])==float(base[k])
            assert (row['test_pass']=='True')==(float(row['test_nmse'])<=q['nmse_threshold'] and float(row['test_max'])<=q['max_error_threshold'])
            out.append({'task':tid,'pool':pool,'method':method,'arm':r['arm'],'seed':r['seed'],'slots':ai[r['arm']]['slots'],'parameters':r[method],'validation_nmse':r[method+'_val'][0],'validation_max':r[method+'_val'][1],'test_nmse':float(row['test_nmse']),'test_max':float(row['test_max']),'outer_nmse':float(row['outer_nmse']),'outer_max':float(row['outer_max'])})
            return row
        for m in ('fixed','optimized'):
            i=min((i for i,r in enumerate(rs) if ai[r['arm']]['slots']<=8),key=lambda i:rs[i][m+'_val'][0])
            assert i==c[m+'_budget8'];check(i,m,'budget8')
        a=sel[tid,'budget8','optimized'];b=sel[tid,'budget8','fixed'];gs[v['family']].append(math.log((float(a['test_nmse'])+1e-10)/(float(b['test_nmse'])+1e-10)))
        for pool in counts:
            ids=[i for i,r in enumerate(rs) if pool=='mixed_allowed' or all(k==pool for k in ai[r['arm']]['seq'])]
            feas=[i for i in ids if rs[i]['optimized_val'][0]<=q['nmse_threshold'] and rs[i]['optimized_val'][1]<=q['max_error_threshold']]
            i=min(feas,key=lambda i:(ai[rs[i]['arm']]['slots'],rs[i]['optimized_val'][0])) if feas else min(ids,key=lambda i:rs[i]['optimized_val'][0])
            assert i==c[pool]['index'] and bool(feas)==c[pool]['validation_pass']
            row=check(i,'optimized',pool);assert (row['validation_pass']=='True')==bool(feas)
            if feas and row['test_pass']=='True':
                counts[pool]+=1
                outside[pool]+=int(float(row['outer_nmse'])<=q['nmse_threshold'] and float(row['outer_max'])<=q['max_error_threshold'])
    groups=[np.array(gs[f]) for f in q['families']];point=1-math.exp(st.mean(st.mean(g) for g in groups));rng=np.random.default_rng(q['bootstrap_seed'])
    sims=[g[rng.integers(len(g),size=(q['bootstrap_replicates'],len(g)))].mean(1) for g in groups]
    ci=np.percentile(1-np.exp(np.mean(sims,axis=0)),[2.5,97.5])
    np.testing.assert_allclose([point,*ci],[s['primary']['improvement'],*s['primary']['ci95']],rtol=1e-12,atol=1e-14)
    for k,n in counts.items():assert n==sum(v['confirmed'] for v in s['atlas'][k].values())
    (p/'selected_parameters.json').write_text(json.dumps(out,separators=(',',':'),allow_nan=False)+'\n')
    result={'rows':len(rr),'selected':len(ss),'primary':point,'ci95':ci.tolist(),'freeze_hash_verified':True,'all_predictions_recomputed':True,'confirmed':counts,'also_confirmed_outside':outside}
    (p/'verification.json').write_text(json.dumps(result,indent=2)+'\n');print(json.dumps(result,indent=2))
if __name__=='__main__':
    a=argparse.ArgumentParser();a.add_argument('--out',type=Path,required=True);verify(a.parse_args().out)
