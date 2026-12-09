#!/usr/bin/env python3
"""Recompute published effects without fitting, in an isolated output directory.

The aggregation code here does not call the project's analysis functions.
Prediction checks explicitly share the project forward evaluator; that is a
numerical consistency check, not an independent implementation of the model.
"""
from __future__ import annotations
import argparse, csv, gzip, hashlib, itertools, json, math, os, platform
from pathlib import Path
import shutil, statistics, subprocess, sys, traceback
import numpy as np


def read(p):
    return json.loads(p.read_text())


def rows(p):
    with p.open(newline='') as f:
        return list(csv.DictReader(f))


def sha(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()


def restore(src, out):
    shutil.copytree(src, out)
    restored=[]
    for p in sorted(out.rglob('*.gz.part00')):
        base=p.name[:-7]
        parts=sorted(p.parent.glob(base+'.part*'))
        z=b''.join(q.read_bytes() for q in parts)
        dest=p.with_name(base[:-3])
        dest.write_bytes(gzip.decompress(z))
        restored.append({'path':str(dest.relative_to(out)), 'parts':len(parts), 'sha256':sha(dest)})
    for p in sorted(out.rglob('*.gz')):
        dest=p.with_suffix('')
        if not dest.exists():
            dest.write_bytes(gzip.decompress(p.read_bytes()))
            restored.append({'path':str(dest.relative_to(out)), 'parts':1, 'sha256':sha(dest)})
    return restored


def bootstrap(groups, q, effect='relative', weights=None):
    g=[np.asarray(z,dtype=float) for z in groups]
    if not all(x.size and np.all(np.isfinite(x)) for x in g):
        raise ValueError('Missing or non-finite observations')
    w=np.ones(len(g))/len(g) if weights is None else np.asarray(weights)
    rng=np.random.default_rng(q['bootstrap_seed'])
    b=np.stack([x[rng.integers(len(x),size=(q['bootstrap_replicates'],len(x)))].mean(1) for x in g])
    point=float(w@np.array([x.mean() for x in g])); samples=w@b
    if effect=='relative':
        point=float(-np.expm1(point)); samples=-np.expm1(samples)
    return point, np.percentile(samples,[2.5,97.5]).tolist()


def checked(label, point, ci, expected, count, unit, extra=None):
    ep=expected.get('improvement',expected.get('relative_improvement',expected.get('difference')))
    ec=expected.get('ci95',[expected.get('ci95_low'),expected.get('ci95_high')])
    np.testing.assert_allclose([point,*ci],[ep,*ec],rtol=1e-11,atol=1e-12)
    d={'experiment':label,'effect':point,'ci95':ci,'independent_functions':count,
       'effect_kind':unit,'published_decision':expected['decision'],'summary_matches_raw':True}
    if extra:d.update(extra)
    return d


def aggregate(p, repo):
    found=[]
    for name in ('pilot_v001','pilot_v002'):
        d=p/name;q=read(d/'config.json'); rr=rows(d/'holdout/metrics.csv')
        ix={(r['task_id'],r['recipe'],int(r['seed'])):r for r in rr}
        tasks=[z for z in read(d/'manifest.json') if z['split']=='holdout']
        if name=='pilot_v001':
            choices=read(d/'holdout/choices.json'); ss=read(d/'summary.json')
            selection={t['task_id']:choices[t['task_id']]['feature_selected'] for t in tasks}
            baseline=read(d/'selector.json')['global_recipe']
        else:
            frozen=read(d/'frozen_v002.json');ss=read(d/'summary_v002.json')
            selection={t['task_id']:frozen['choices'][t['task_id']]['recipe'] for t in tasks}
            baseline=q['recipes'][frozen['model']['base']]
            q.update(read(repo/'configs/selector_v002.json'))
        groups=[]
        for fam in q['families']:
            g=[]
            for t in tasks:
                if t['family']!=fam:continue
                tid=t['task_id'];vals=[]
                for method in (selection[tid],baseline):
                    vals.append(statistics.median(float(ix[tid,method,s]['test_nmse']) for s in q['initialization_seeds']))
                g.append(math.log((vals[0]+q['error_floor'])/(vals[1]+q['error_floor'])))
            groups.append(g)
        point,ci=bootstrap(groups,q)
        found.append(checked(name,point,ci,ss['primary'],len(tasks),'relative_error_reduction'))
    d=p/'motif_v001';q=read(d/'config.json');rr=rows(d/'metrics.csv');ss=read(d/'summary.json')
    gs=[[math.log((float(r['graph'])+1e-12)/(float(r['dense_unary'])+1e-12)) for r in rr if r['family']==f] for f in q['primary_families']]
    a,c=bootstrap(gs,q);found.append(checked('motif_v001',a,c,ss['primary'],sum(map(len,gs)),'relative_error_reduction'))
    d=p/'layer_v001';q=read(d/'config.json');rr=rows(d/'metrics.csv');ss=read(d/'summary.json');ts=read(d/'manifest.json')
    ix={(r['task_id'],r['arm_id'],int(r['seed'])):float(r['test_nmse']) for r in rr}
    gs=[]
    for fam,ma,rv in [('relu_then_sin','d2:relu-sin:cross','d2:sin-relu:cross'),('sin_then_relu','d2:sin-relu:cross','d2:relu-sin:cross')]:
        g=[]
        for t in ts:
            if t['family']!=fam:continue
            a,b=[statistics.median(ix[t['id'],arm,s] for s in q['seeds']) for arm in (ma,rv)]
            g.append(math.log((a+1e-12)/(b+1e-12)))
        gs.append(g)
    a,c=bootstrap(gs,q);found.append(checked('layer_v001',a,c,ss['primary'],sum(map(len,gs)),'relative_error_reduction'))
    d=p/'layer_v003';q=read(d/'config.json');rr=rows(d/'metrics.csv');ss=read(d/'summary.json');ts=read(d/'manifest.json')
    ix={(r['task'],r['first'],r['second'],r['mask'],int(r['seed'])):float(r['test_nmse']) for r in rr}
    pairs=list(itertools.product(('relu','sin','tanh','gaussian'),repeat=2));gs=[]
    for fam in q['families']:
        g=[]
        for t in ts:
            if t['cohort']!='C' or t['family']!=fam:continue
            v=[]
            for k in ('cross0','cross1','cross2'):
                for aa,bb in pairs:
                    e1,e0=[statistics.median(ix[t['id'],aa,bb,mask,s] for s in q['new_seeds']) for mask in (k,'block')]
                    v.append(math.log((e1+1e-12)/(e0+1e-12)))
            g.append(statistics.mean(v))
        gs.append(g)
    a,c=bootstrap(gs,q,weights=[-.5,-.5,1/3,1/3,1/3])
    found.append(checked('layer_v003',a,c,ss['primary'],30,'relative_interaction_of_error_ratios',{'metric_rows':len(rr),'trajectory_check_unavailable':True}))
    d=p/'translation_v001';q=read(d/'config.json');rr=rows(d/'selected.csv');ss=read(d/'summary.json');ts=read(d/'manifest.json')
    ix={(r['task'],r['pool'],r['method']):r for r in rr};gs=[]
    for fam in q['families']:
        g=[]
        for t in ts:
            if t['family']!=fam:continue
            a,b=[float(ix[t['id'],'budget8',method]['test_nmse']) for method in ('optimized','fixed')]
            g.append(math.log((a+1e-10)/(b+1e-10)))
        gs.append(g)
    a,c=bootstrap(gs,q)
    counts={m:sum(r['pool']=='budget8' and r['method']==m and r['test_pass']=='True' and r['validation_pass']=='True' for r in rr) for m in ('fixed','optimized')}
    found.append(checked('translation_v001',a,c,ss['primary'],len(ts),'relative_error_reduction',{'budget8_confirmed':counts}))
    for name,method in [('search_v001','adaptive'),('search_v002','strat_adaptive')]:
        d=p/name;q=read(d/'holdout/config.json');ss=read(d/'summary.json');rr=rows(d/'selected_metrics.csv');ts=read(d/'holdout/manifest.json')
        ix={(r['task'],r['method'],int(r['rep']),int(r['threshold'])):int(r['confirmed']) for r in rr};gs=[]
        for fam in q['families']:
            gs.append([statistics.mean(ix[t['id'],method,s,1]-ix[t['id'],ss['control'],s,1] for s in q['replicates']) for t in ts if t['family']==fam])
        a,c=bootstrap(gs,q,effect='difference')
        found.append(checked(name,a,c,ss['primary'],len(ts),'success_probability_difference',{'selected_metric_rows':len(rr)}))
    d=p/'transfer_v001';q=read(d/'config.json');ss=read(d/'summary.json');rr=rows(d/'selected_metrics.csv');ts=read(d/'manifest.json')
    ix={(r['task'],r['label']):r for r in rr if r['kind']=='library'}
    for label,aa,bb,fams,ek in [('primary','original','activation_control',['gated'],'primary'),('wire_secondary','original_wire_subset','wire_control',['gated'],'wire_secondary'),('product_secondary','product','additive',['gated','windowed'],'product_secondary')]:
        gs=[[int(ix[t['id'],aa]['confirmed'])-int(ix[t['id'],bb]['confirmed']) for t in ts if t['family']==f] for f in fams]
        a,c=bootstrap(gs,q,effect='difference')
        found.append(checked('transfer_v001:'+label,a,c,ss[ek],sum(map(len,gs)),'success_probability_difference',{'scope':'primary' if label=='primary' else 'exploratory'}))
    return found


def predictions(p):
    from fbi import translation, transfer, dag_search, search_v002
    checks=[];max_delta=0.0
    def close(a,b):
        nonlocal max_delta
        a=np.asarray(a);b=np.asarray(b);max_delta=max(max_delta,float(np.max(abs(a-b))))
        np.testing.assert_allclose(a,b,rtol=1e-10,atol=1e-12)
    def err(a):return [float(np.sqrt(np.mean(a*a))),float(np.max(abs(a)))]
    d=p/'translation_v001';q=read(d/'config.json');ts={t['id']:t for t in read(d/'manifest.json')};aa={a['id']:a for a in translation.arms()}
    sel=read(d/'selected_parameters.json');max_delta=0.0
    for z in sel:
        obs=translation.observed(ts[z['task']],q,True)
        for xx,yy,key in [('xv','yv','validation'),('xt','yt','test'),('xo','yo','outer')]:
            e=translation.predict(np.array(z['parameters']),aa[z['arm']],obs[xx])-obs[yy]
            close([float(np.mean(e*e)),float(np.max(abs(e)))],[z[key+'_nmse'],z[key+'_max']])
    checks.append({'experiment':'translation_v001','selected_models':len(sel),'prediction_datasets_per_model':3,'max_absolute_metric_difference':max_delta,'source':'shared project forward evaluator','all_candidate_choices_verified':False})
    d=p/'transfer_v001';q=read(d/'config.json');ts={t['id']:t for t in read(d/'manifest.json')};lib=read(d/'library.json');sel=read(d/'library_selected.json')
    ix={(r['task'],r['label']):r for r in rows(d/'selected_metrics.csv') if r['kind']=='library'};max_delta=0.0
    for z in sel:
        obs=search_v002.observed(ts[z['task']],q,True);r=ix[z['task'],z['label']]
        close(err(transfer.pred(z,lib,obs['x'])-obs['y']),z['train'])
        close(err(transfer.pred(z,lib,obs['xv'])-obs['yv']),z['val'])
        close(err(transfer.pred(z,lib,obs['xt'])-obs['yt']),[float(r['test_rmse']),float(r['test_max'])])
        close(err(transfer.pred(z,lib,obs['xo'])-obs['yo']),[float(r['outer_rmse']),float(r['outer_max'])])
    checks.append({'experiment':'transfer_v001','selected_models':len(sel),'prediction_datasets_per_model':4,'max_absolute_metric_difference':max_delta,'source':'shared project forward evaluator','all_candidate_choices_verified':False})
    for name,module in [('search_v001',dag_search),('search_v002',search_v002)]:
        d=p/name;q=read(d/'holdout/config.json');ts={t['id']:t for t in read(d/'holdout/manifest.json')};sel=read(d/'holdout/selected.json')
        ix={(r['task'],r['method'],int(r['rep']),int(r['threshold'])):r for r in rows(d/'selected_metrics.csv')};count=0;max_delta=0.0
        for z in sel:
            if 'g' not in z:continue
            obs=module.observed(ts[z['task']],q,True);r=ix[z['task'],z['method'],z['rep'],z['threshold']];g=dag_search.graph_tuple(z['g']);w=np.array(z['p'])
            close(err(dag_search.predict(w,g,obs['xv'])-obs['yv']),z['val'])
            close(err(dag_search.predict(w,g,obs['xt'])-obs['yt']),[float(r['test_rmse']),float(r['test_max'])])
            close(err(dag_search.predict(w,g,obs['xo'])-obs['yo']),[float(r['outer_rmse']),float(r['outer_max'])]);count+=1
        checks.append({'experiment':name,'selected_models':count,'prediction_datasets_per_model':3,'max_absolute_metric_difference':max_delta,'source':'shared project forward evaluator','all_candidate_choices_verified':False})
    return checks


def main():
    ap=argparse.ArgumentParser();ap.add_argument('--repo',type=Path,required=True);ap.add_argument('--out',type=Path,required=True);args=ap.parse_args()
    repo=args.repo.resolve();out=args.out.resolve();out.mkdir(parents=True,exist_ok=False)
    sys.path.insert(0,str(repo/'src'))
    import scipy
    try:
        revision=subprocess.check_output(['git','rev-parse','HEAD'],cwd=repo,text=True,stderr=subprocess.DEVNULL).strip()
    except (OSError,subprocess.CalledProcessError):
        revision='source archive without .git; use release manifest'
    res={'schema':1,'git_commit':revision,
         'environment':{'python':sys.version,'numpy':np.__version__,'scipy':scipy.__version__,'platform':platform.platform(),'dtype':'float64','blas_threads':{k:os.getenv(k) for k in ('OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS')}},
         'scope':'Independent aggregation; selected predictions share numerical evaluators. No fitting rerun.'}
    res['restored']=restore(repo/'results',out/'restored')
    env={**os.environ,'PYTHONPATH':str(repo/'src'),'OPENBLAS_NUM_THREADS':'1','OMP_NUM_THREADS':'1','MKL_NUM_THREADS':'1'}
    pairs=[('layer_v001','verify_layer_atlas'),('layer_v002','verify_layer_atlas_v002'),('layer_v003','verify_layer_v003'),('translation_v001','verify_translation'),('search_v001','verify_dag_search'),('search_v002','verify_search_v002'),('transfer_v001','verify_transfer')]
    vr=[]
    for name,mod in pairs:
        run=subprocess.run([sys.executable,'-m','fbi.'+mod,'--out',str(out/'restored'/name)],cwd=repo,env=env,text=True,capture_output=True)
        (out/(name+'_verifier.log')).write_text(run.stdout+run.stderr)
        vr.append({'experiment':name,'returncode':run.returncode,'status':'PASS' if run.returncode==0 else 'UNAVAILABLE_OR_ERROR','last_line':(run.stdout+run.stderr).strip().splitlines()[-1]})
    res['original_verifiers']=vr
    res['effects']=aggregate(out/'restored',repo)
    res['prediction_checks']=predictions(out/'restored')
    res['input_sha256']={str(x.relative_to(repo)):sha(x) for x in sorted((repo/'results').rglob('*')) if x.is_file()}
    (out/'audit.json').write_text(json.dumps(res,indent=2,ensure_ascii=False,allow_nan=False)+'\n')
    print(json.dumps({'effects':res['effects'],'prediction_checks':res['prediction_checks'],'original_verifiers':vr},indent=2,ensure_ascii=False))


if __name__=='__main__':
    main()
