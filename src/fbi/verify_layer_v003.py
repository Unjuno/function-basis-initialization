"""Independent aggregation from frozen v003 CSVs; no call to training or summarize."""
import argparse,csv,json,hashlib,math,statistics as st
from pathlib import Path
from collections import defaultdict
import numpy as np
def verify(p):
    q=json.loads((p/'config.json').read_text()); s=json.loads((p/'summary.json').read_text()); f=json.loads((p/'freeze.json').read_text())
    ts=json.loads((p/'manifest.json').read_text()); masks=json.loads((p/'masks.json').read_text())
    for m in masks.values():
        m=np.array(m); assert np.all(m.sum(0)==4) and np.all(m.sum(1)==4) and np.all((m==0)|(m==1))
    acts=['relu','sin','tanh','gaussian'];pairs=[(a,b) for a in acts for b in acts]
    rows=list(csv.DictReader((p/'metrics.csv').open())); tr=list(csv.DictReader((p/'trajectories.csv').open()))
    expected=set()
    for t in ts:
        if t['cohort']=='C':
            expected.update((t['id'],a,b,k,str(seed)) for a,b in pairs for k in masks for seed in q['new_seeds'])
        else:
            expected.update((t['id'],a,b,'cross0',str(seed)) for a,b in [('relu','sin'),('sin','relu')] for seed in q['old_seeds'])
    def key(r):return tuple(r[k] for k in ('task','first','second','mask','seed'))
    ix={key(r):r for r in rows}
    assert set(ix)==expected and len(ix)==len(rows)==7872==f['fits']
    assert all(math.isfinite(float(r[k])) and float(r[k])>=0 for r in rows for k in ('test_nmse','validation_nmse'))
    tkey={(*key(r),r['step'],r['layer']) for r in tr}
    assert tkey=={(*z,str(step),str(l)) for z in expected for step in q['checkpoints'] for l in (1,2)}
    assert len(tkey)==len(tr)==62976
    assert all(math.isfinite(float(r[k])) and float(r[k])>=0 for r in tr for k in ('rms','rank','small_derivative','grad_rms','train_nmse'))
    def e(t,a,b,k,seeds):return st.median(float(ix[t,a,b,k,str(seed)]['test_nmse']) for seed in seeds)
    def lr(a,b):return math.log((a+1e-12)/(b+1e-12))
    gs=[]; family_mask={}
    for fam in q['families']:
        g=[];dm=defaultdict(list)
        for t in ts:
            if t['cohort']!='C' or t['family']!=fam:continue
            v=[]
            for k in ('cross0','cross1','cross2'):
                z=st.mean(lr(e(t['id'],a,b,k,q['new_seeds']),e(t['id'],a,b,'block',q['new_seeds'])) for a,b in pairs)
                v.append(z);dm[k].append(z)
            g.append(st.mean(v))
        gs.append(np.array(g))
        family_mask[fam]={k:1-math.exp(st.mean(v)) for k,v in dm.items()}
        for k,v in family_mask[fam].items():assert abs(v-s['mask_effects'][fam][k])<1e-12
    point=1-math.exp(st.mean(g.mean() for g in gs[2:])-st.mean(g.mean() for g in gs[:2]))
    rng=np.random.default_rng(q['bootstrap_seed']);bs=[g[rng.integers(len(g),size=(q['bootstrap_replicates'],len(g)))].mean(1) for g in gs]
    ci=np.percentile(1-np.exp(np.mean(bs[2:],axis=0)-np.mean(bs[:2],axis=0)),[2.5,97.5])
    assert abs(point-s['primary']['improvement'])<1e-12;np.testing.assert_allclose(ci,s['primary']['ci95'],rtol=1e-12,atol=1e-12)
    for coh in ('A','B'):
        for label,seeds in [('old',[11,29]),('new',[47,71])]:
            v=[]
            for t in ts:
                if t['cohort']!=coh:continue
                a,b=('relu','sin') if t['family']=='relu_then_sin' else ('sin','relu')
                v.append(lr(e(t['id'],a,b,'cross0',seeds),e(t['id'],b,a,'cross0',seeds)))
            assert len(v)==12 and abs(1-math.exp(st.mean(v))-s['crossed_order'][coh+':'+label]['improvement'])<1e-12
            assert sum(z<0 for z in v)==s['crossed_order'][coh+':'+label]['wins']
    if (p/'arrays').exists():
        assert {x.name:hashlib.sha256(x.read_bytes()).hexdigest() for x in (p/'arrays').glob('*.npz')}==f['array_sha256']
    # Per-model plateau diagnostic, not a new inferential test. C only, train loss.
    new={key(r):float(r['train_nmse']) for r in tr if r['task'].startswith('C:') and r['step']=='75' and r['layer']=='1'}
    fin={key(r):float(r['train_nmse']) for r in tr if r['task'].startswith('C:') and r['step']=='150' and r['layer']=='1'}
    assert len(new)==len(fin)==7680
    diag={'train_loss_worsened_75_to_150':sum(fin[k]>new[k] for k in fin),'train_loss_improvement_lt_1pct':sum(fin[k]>.99*new[k] for k in fin),'n':len(fin)}
    # Separate descriptive table of all 320 new task-family/architecture cells.
    out=[]
    for fam in q['families']:
        for a,b in pairs:
            for k in masks:
                vs=[e(t['id'],a,b,k,q['new_seeds']) for t in ts if t['cohort']=='C' and t['family']==fam]
                out.append({'family':fam,'first':a,'second':b,'mask':k,'median_nmse':st.median(vs),'geomean_nmse':math.exp(st.mean(math.log(z+1e-12) for z in vs))})
    with (p/'atlas.csv').open('w',newline='') as h:w=csv.DictWriter(h,fieldnames=list(out[0]));w.writeheader();w.writerows(out)
    v={'verified_models':len(rows),'verified_trajectory_rows':len(tr),'verified_mask_contrasts':15,'verified_crossed_order_cells':4,'primary_bootstrap_verified':True,'checkpoint_hashes_verified':(p/'arrays').exists(),'primary':point,'ci95':ci.tolist(),'atlas_cells':len(out),'diagnostic':diag}
    (p/'verification.json').write_text(json.dumps(v,indent=2)+'\n')
    print(json.dumps(v,indent=2))
if __name__=='__main__':
    a=argparse.ArgumentParser();a.add_argument('--out',type=Path,required=True);verify(a.parse_args().out)
