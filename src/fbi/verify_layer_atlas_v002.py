"""Verify published layer-v001 metrics, confidence intervals, topology and raw descriptors.

Run against the original output folder or restored CSV archives. For full verification
the per-seed descriptor archive is also required. Raw weight snapshots are optional.
This script deliberately reimplements aggregation without calling layer_atlas.contrast.
"""
from __future__ import annotations
import argparse
from pathlib import Path
import csv, json, hashlib, statistics as st, math, collections, gzip
import numpy as np

def audit(p):
    s=json.loads((p/'summary.json').read_text());cfg=json.loads((p/'config.json').read_text())
    aa=json.loads((p/'arms.json').read_text());ts=json.loads((p/'manifest.json').read_text())
    fr=json.loads((p/'freeze.json').read_text());fam={t['id']:t['family'] for t in ts}
    if (p/'validation.csv').is_file():
        assert hashlib.sha256((p/'validation.csv').read_bytes()).hexdigest()==fr['validation_sha256']
    rows=list(csv.DictReader((p/'metrics.csv').open()));desc=list(csv.DictReader((p/'layer_descriptors.csv').open()))
    ix={(r['task_id'],r['arm_id'],r['seed']):r for r in rows}
    expected={(t['id'],a['id'],str(seed)) for t in ts for a in aa for seed in cfg['seeds']}
    assert set(ix)==expected and len(ix)==len(rows)==17760
    assert all(r['family']==fam[r['task_id']] for r in rows)
    for r in rows:
        assert all(math.isfinite(float(r[k])) and float(r[k])>=0 for k in ('validation_nmse','test_nmse'))
    di={(r['task_id'],r['arm_id'],r['seed'],r['layer'],r['stage']) for r in desc}
    de={(t['id'],a['id'],str(seed),str(l),stage) for t in ts for a in aa for seed in cfg['seeds'] for l in range(1,len(a['sequence'])+1) for stage in ('initial','final')}
    assert len(desc)==len(di)==len(de)==100800 and di==de
    cols=['rms','effective_rank','small_derivative_fraction']
    for r in desc:
        rms,rank,small=[float(r[k]) for k in cols]
        assert math.isfinite(rms) and rms>=0 and math.isfinite(rank) and 0<=rank<=26+1e-9 and 0<=small<=1
    if (p/'arrays').is_dir():
        arr={x.name:hashlib.sha256(x.read_bytes()).hexdigest() for x in (p/'arrays').glob('*.npz')}
        assert arr==fr['array_sha256']
    def val(t,a):
        return st.median(float(ix[t,a,str(seed)]['test_nmse']) for seed in cfg['seeds'])
    gs=[]
    for f,ma,rv in [('relu_then_sin','d2:relu-sin:cross','d2:sin-relu:cross'),('sin_then_relu','d2:sin-relu:cross','d2:relu-sin:cross')]:
        gs.append([math.log((val(t['id'],ma)+1e-12)/(val(t['id'],rv)+1e-12)) for t in ts if t['family']==f])
    point=1-math.exp(st.mean(st.mean(g) for g in gs))
    assert abs(point-s['primary']['improvement'])<1e-12
    rng=np.random.default_rng(cfg['bootstrap_seed'])
    boot=[]
    for g in gs:
        a=np.asarray(g);ids=rng.integers(len(a),size=(cfg['bootstrap_replicates'],len(a)));boot.append(a[ids].mean(1))
    ci=np.percentile(1-np.exp(np.mean(boot,axis=0)),[2.5,97.5])
    np.testing.assert_allclose(ci,s['primary']['ci95'],rtol=1e-12,atol=1e-12)
    assert sum(v< -1e-12 for g in gs for v in g)==s['primary']['wins']
    assert sum(v>1e-12 for g in gs for v in g)==s['primary']['losses']
    for f in cfg['families']:
        for depth in (2,3):
            pool=[a for a in aa if len(a['sequence'])==depth]
            for k in range(depth-1):
                pairs=[]
                for a in pool:
                    if a['topology'][k]!='block':continue
                    b=a['id'].rsplit(':',1)[0]+':'+'-'.join('cross' if i==k else z for i,z in enumerate(a['topology']))
                    pairs.append((a['id'],b))
                v=1-math.exp(st.mean(st.mean(math.log((val(t['id'],b)+1e-12)/(val(t['id'],a)+1e-12)) for a,b in pairs) for t in ts if t['family']==f))
                assert abs(v-s['topology'][f'{f}:d{depth}:edge{k+1}']['cross_vs_block_improvement'])<1e-12
    atlas=list(csv.DictReader((p/'atlas.csv').open()))
    assert len(atlas)==len({(r['family'],r['arm_id']) for r in atlas})==1480
    for r in atlas:
        vs=[val(t['id'],r['arm_id']) for t in ts if t['family']==r['family']]
        assert math.isclose(st.median(vs),float(r['median_nmse']),rel_tol=1e-12,abs_tol=1e-15)
        assert math.isclose(math.exp(st.mean(math.log(v+1e-12) for v in vs)),float(r['geomean_nmse']),rel_tol=1e-12,abs_tol=1e-15)
    groups=collections.defaultdict(list)
    for r in desc:groups[(fam[r['task_id']],r['arm_id'],r['layer'],r['stage'],r['task_id'])].append(r)
    grouped=collections.defaultdict(list)
    for (f,a,l,stage,t),rs in groups.items():
        assert len(rs)==2
        grouped[(f,a,l,stage)].append([st.median(float(r[c]) for r in rs) for c in cols])
    fields=['family','arm_id','layer','stage','n_functions',*[c+'_median' for c in cols]]
    import io
    buf=io.StringIO(newline='');w=csv.writer(buf);w.writerow(fields)
    for key,vs in sorted(grouped.items()):
        assert len(vs)==6
        w.writerow([*key,len(vs),*[st.median(v[i] for v in vs) for i in range(3)]])
    expected_atlas=buf.getvalue().encode()
    f=p/'layer_atlas.csv'
    if f.exists():assert f.read_bytes()==expected_atlas
    else:f.write_bytes(expected_atlas)
    out={"models":len(rows),"descriptor_rows":len(desc),"approximation_atlas_cells":len(atlas),
         "layer_atlas_cells":len(grouped),"primary_improvement":point,"primary_ci95":ci.tolist(),
         "topology_contrasts_verified":15,"primary_bootstrap_verified":True,
         "snapshot_hashes_verified":(p/'arrays').is_dir(),"validation_hash_verified":(p/'validation.csv').is_file()}
    print(json.dumps(out,indent=2));return out

if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('--out',type=Path,required=True);args=parser.parse_args();audit(args.out)
