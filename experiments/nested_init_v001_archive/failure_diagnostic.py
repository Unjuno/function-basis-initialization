"""Post hoc, read-only diagnostic of nested-init-v001 confirmation failures.

Prediction clusters are descriptive similarity groups, NOT optimization basins.
This script does not import fitting code and never re-fits a model.
"""
import csv
import gzip
import hashlib
import json
from collections import Counter
from pathlib import Path

import numpy as np
from scipy.cluster.hierarchy import fcluster, linkage
from scipy.spatial.distance import pdist

ROOT = Path(__file__).resolve().parent
SOURCE = ROOT / 'results_confirm'
OUT = ROOT / 'failure_diagnostic'
ARMS = ('direct', 'staged_random', 'staged_tangent')
TOLS = (.001, .01, .05)


def sha(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def response(p, x):
    p = np.asarray(p)
    if len(p) == 5:
        h = np.sin(p[0]*x+p[1])
    elif len(p) == 8:
        h = np.sin(p[2]*x+p[3]+p[4]*np.sin(p[0]*x+p[1]))
    elif len(p) == 11:
        h = np.sin(p[5]*x+p[6]+p[7]*np.sin(p[2]*x+p[3]+p[4]*np.sin(p[0]*x+p[1])))
    else:
        raise ValueError(len(p))
    return p[-3]*h+p[-2]*x+p[-1]


def target(t, x):
    return np.sin(t['w']*x+t['p']+t['d']*np.sin(t['m']*x+t['q']+t['d2']*np.sin(t['m2']*x+t['q2'])))+t['l']*x


def error(pred, truth):
    e = pred-truth
    return float(np.sqrt(np.mean(e*e))), float(np.max(np.abs(e)))


def passes(e):
    return bool(e[0] <= .01 and e[1] <= .05)


def clusters(predictions, tolerance):
    a = np.asarray(predictions)
    if len(a) <= 1:
        return len(a)
    distances = pdist(a, metric='euclidean') / np.sqrt(a.shape[1])
    return int(np.unique(fcluster(linkage(distances, method='complete'), tolerance, criterion='distance')).size)


def distribution(values):
    values = np.asarray(values, dtype=float)
    return dict(n=len(values), mean=float(values.mean()),
                min=float(values.min()), q25=float(np.percentile(values,25)),
                median=float(np.median(values)), q75=float(np.percentile(values,75)),
                max=float(values.max())) if len(values) else dict(n=0)


def main():
    OUT.mkdir(exist_ok=False)
    source_hash = sha(SOURCE/'frozen_fits.json.gz')
    with gzip.open(SOURCE/'frozen_fits.json.gz','rt') as f:
        records=json.load(f)
    xt = -2+4*(np.arange(512)+.5)/512
    xo = np.r_[np.linspace(-4,-2,257)[:-1],np.linspace(2,4,257)[1:]]
    fit_rows=[]; arm_rows=[]; cluster_rows=[]
    max_saved_metric_difference=0.
    for rec in records:
        task=rec['task']; mu=rec['norm']['mu']; sd=rec['norm']['sd']
        xv=np.sort(np.random.default_rng(np.random.SeedSequence(task['identity']+[991])).uniform(-2,2,96))
        yt=(target(task,xt)-mu)/sd; yv=(target(task,xv)-mu)/sd; yo=(target(task,xo)-mu)/sd
        for arm_name in ARMS:
            arm=rec['arms'][arm_name]
            final=[f for f in arm['fits'] if f['depth']==3]
            fitted=[]
            for f in arm['fits']:
                va=error(response(f['p'],xv),yv); te=error(response(f['p'],xt),yt); oe=error(response(f['p'],xo),yo)
                max_saved_metric_difference=max(max_saved_metric_difference,max(abs(np.asarray(va)-f['val'])))
                row=dict(task=task['id'],index=task['index'],arm=arm_name,fit=f['id'],depth=f['depth'],
                    parent=f['parent'],selected=int(f['id']==arm['selected']),nfev=f['nfev'],status=f['status'],
                    optimality=f['optimality'],train_rmse=f['train'][0],val_rmse=va[0],val_max=va[1],
                    test_rmse=te[0],test_max=te[1],outer_rmse=oe[0],outer_max=oe[1],
                    val_pass=int(passes(va)),test_pass=int(passes(te)),
                    passed=int(passes(va) and passes(te)),outer_pass=int(passes(va) and passes(te) and passes(oe)))
                fit_rows.append(row); fitted.append(row)
            selected=next(f for f in fitted if f['selected'])
            deep=[f for f in fitted if f['depth']==3]
            arm_row={k:selected[k] for k in ('task','index','arm','val_rmse','val_max','test_rmse','test_max','outer_rmse','outer_max','val_pass','test_pass','passed','outer_pass')}
            arm_row.update(selected_status=selected['status'],selected_nfev=selected['nfev'],
                selected_optimality=selected['optimality'],any_final_pass=int(any(f['passed'] for f in deep)),
                final_pass_count=sum(f['passed'] for f in deep),final_cap_hits=sum(f['status']==0 for f in deep),
                final_terminated_count=sum(f['status']>0 for f in deep),
                final_fit_count=len(deep),val_accept_test_reject=int(selected['val_pass'] and not selected['test_pass']),
                in_range_accept_outer_reject=int(selected['passed'] and not selected['outer_pass']),
                teacher_outer_frequency=task['w'],teacher_middle_frequency=task['m'],
                teacher_inner_frequency=task['m2'],teacher_outer_coupling=task['d'],teacher_inner_coupling=task['d2'])
            arm_rows.append(arm_row)
            for depth in (1,2,3):
                ff=[f for f in arm['fits'] if f['depth']==depth]
                if not ff:
                    continue
                for subset,fs in [('all',ff),('first12',ff[:12])]:
                    if len(ff)<=12 and subset=='first12':
                        continue
                    for stage in ('initial','final'):
                        field='p0' if stage=='initial' else 'p'
                        pred=[response(f[field],xt) for f in fs]
                        for tol in TOLS:
                            cluster_rows.append(dict(task=task['id'],index=task['index'],arm=arm_name,depth=depth,
                                subset=subset,stage=stage,threshold=tol,n_fits=len(fs),
                                prediction_clusters=clusters(pred,tol)))
    by={(r['index'],r['arm']):r for r in arm_rows}
    summary={}
    for arm_name in ARMS:
        rr=[r for r in arm_rows if r['arm']==arm_name]
        deep=[r for r in fit_rows if r['arm']==arm_name and r['depth']==3]
        failed=[r for r in rr if not r['passed']]
        summary[arm_name]=dict(n=len(rr),passed=sum(r['passed'] for r in rr),outer_pass=sum(r['outer_pass'] for r in rr),
            val_accept_test_reject=sum(r['val_accept_test_reject'] for r in rr),
            in_range_accept_outer_reject=sum(r['in_range_accept_outer_reject'] for r in rr),
            selected_fail_but_another_final_pass=sum(not r['passed'] and r['any_final_pass'] for r in rr),
            failed_tasks=len(failed),failed_tasks_all_final_terminated=sum(r['final_cap_hits']==0 for r in failed),
            failed_selected_status_counts=dict(Counter(str(r['selected_status']) for r in failed)),
            final_status_counts=dict(Counter(str(r['status']) for r in deep)),
            final_nfev=distribution([r['nfev'] for r in deep]),
            failed_selected_nfev=distribution([r['selected_nfev'] for r in failed]))
    groups={
        'all':set(range(len(records))),
        'direct_pass_tangent_fail':{j for j in range(len(records)) if by[j,'direct']['passed'] and not by[j,'staged_tangent']['passed']},
        'direct_pass_random_fail':{j for j in range(len(records)) if by[j,'direct']['passed'] and not by[j,'staged_random']['passed']},
        'all_three_pass':{j for j in range(len(records)) if all(by[j,a]['passed'] for a in ARMS)},
        'direct_fail':{j for j in range(len(records)) if not by[j,'direct']['passed']}}
    grouped_clusters={}
    for group,ids in groups.items():
        stat={}
        for arm_name in ARMS:
            for depth in (1,2,3):
                for subset in ('all','first12'):
                    for stage in ('initial','final'):
                        for tol in TOLS:
                            rr=[r for r in cluster_rows if r['index'] in ids and r['arm']==arm_name and r['depth']==depth and r['subset']==subset and r['stage']==stage and r['threshold']==tol]
                            if rr:
                                stat[f'{arm_name}/depth{depth}/{subset}/{stage}/rms{tol}']=distribution([r['prediction_clusters'] for r in rr])
        grouped_clusters[group]=dict(n=len(ids),indices=sorted(ids),statistics=stat)
    direct_fail=[r for r in arm_rows if r['arm']=='direct' and not r['passed']]
    out=dict(scope='Post hoc diagnostic of confirmation set; no refitting; no primary endpoint changes.',
        source_sha256=source_hash,code_sha256=sha(__file__),max_saved_metric_difference=max_saved_metric_difference,
        definition_prediction_clusters='Complete-linkage clustering of 512-point predictions with RMS distance, at post-hoc thresholds 0.001/0.01/0.05. These are similarity groups, not identified optimization basins. Direct all24 and first12 are retained separately because stage arms have12 final fits.',
        methods=summary,groups=grouped_clusters,direct_failures=direct_fail,
        limits=['Associations are post hoc and conditioned on outcomes, not causal evidence.',
                'Solver convergence codes do not establish local or global optimality.',
                'Prediction clusters can be few because fits are all correct; low cluster count alone is not failure.',
                'Direct has24 final fits; stage arms have12. First12 comparison mitigates count mismatch but is not a randomized matched-start experiment.',
                'Selected validation passes do not certify unobserved points or extrapolation.'])
    for name,rows in [('all_fit_metrics.csv',fit_rows),('per_function.csv',arm_rows),('prediction_clusters.csv',cluster_rows)]:
        with (OUT/name).open('x',newline='') as f:
            w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
    with (OUT/'summary.json').open('x') as f:
        json.dump(out,f,indent=2,allow_nan=False)
    assert sha(SOURCE/'frozen_fits.json.gz')==source_hash
    print(json.dumps(dict(methods=summary,direct_failures=direct_fail,
                         selected_group_cluster_summary={k:v for k,v in grouped_clusters['direct_pass_tangent_fail']['statistics'].items() if '/rms0.01' in k}),indent=2))


if __name__=='__main__':
    main()
