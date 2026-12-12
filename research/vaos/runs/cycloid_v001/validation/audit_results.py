"""Recompute saved-result summaries without calling production summary code."""
from __future__ import annotations
import csv
import hashlib
import importlib.util
import json
import math
import sys
sys.dont_write_bytecode=True
from pathlib import Path
import numpy as np
from scipy.stats import beta

ROOT=Path(__file__).resolve().parent.parent
OUT=ROOT/'validation'


def read_csv(path):
    with open(path,newline='') as f:
        return list(csv.DictReader(f))


def load_module(name,path):
    spec=importlib.util.spec_from_file_location(name,path)
    module=importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def audit_toy():
    folder=ROOT/'toy'
    saved=json.loads((folder/'summary.json').read_text())
    protocol=json.loads((folder/'protocol.json').read_text())
    rows=read_csv(folder/'per_run.csv')
    dev=read_csv(folder/'development.csv')
    mod=load_module('toy_for_independent_audit',folder/'run_toy.py')
    errors=[]
    unique={(r['task'],int(r['seed']),r['method']) for r in rows}
    errors.append(len(unique)!=len(rows))
    expected=len(protocol['tasks'])*len(protocol['methods'])*len(protocol['confirmation_seeds'])
    errors.append(len(rows)!=expected)
    max_loss=0.;max_initial=0.;checks=0
    for r in rows:
        fg,w0,_,_=mod.task(r['task'],int(r['seed']))
        final=np.array([float(r['final_w0']),float(r['final_w1'])])
        expected_loss=fg(final)[0]
        stored=float(r['final_loss'])
        if np.isfinite(stored):
            difference=abs(expected_loss-stored)/(1+abs(stored))
            max_loss=max(max_loss,difference)
            errors.append(difference>1e-12)
        initial_difference=abs(fg(w0)[0]-float(r['initial_loss']))
        max_initial=max(max_initial,initial_difference)
        errors.append(int(r['success'])!=int(int(r['hit_step'])<=protocol['steps']))
        checks+=1
    selection_errors=[]
    for task in protocol['tasks']:
        for method in protocol['methods']:
            candidates=[]
            for lr in protocol['learning_rate_grid'][task]:
                subset=[r for r in dev if r['task']==task and r['method']==method and float(r['lr'])==lr]
                candidates.append((float(np.median([float(r['relative_loss']) for r in subset])),lr))
            _,expected_lr=min(candidates)
            if expected_lr!=saved['selected'][task][method]['lr']:
                selection_errors.append([task,method])
    errors.append(bool(selection_errors))
    summary_errors=[]
    for s in saved['summaries']:
        subset=[r for r in rows if r['task']==s['task'] and r['method']==s['method']]
        fields={
            'n':len(subset),
            'successes':sum(int(r['success']) for r in subset),
            'diverged':sum(int(r['diverged']) for r in subset),
            'median_censored_hit_step':float(np.median([int(r['hit_step']) for r in subset])),
            'median_relative_final_loss':float(np.median([float(r['relative_loss']) for r in subset])),
        }
        for key,value in fields.items():
            if value!=s[key]:
                summary_errors.append([s['task'],s['method'],key,value,s[key]])
    errors.append(bool(summary_errors))
    trajectories=np.load(folder/'trajectories.npz')
    max_trace=0.
    for task in protocol['tasks']:
        fg,_,_,_=mod.task(task,100)
        for method in protocol['methods']:
            p=trajectories[f'{task}_{method}_path']
            loss=trajectories[f'{task}_{method}_loss']
            computed=np.array([fg(w)[0] for w in p])
            diff=float(np.max(abs(computed-loss)/(1+abs(loss))))
            max_trace=max(max_trace,diff)
            errors.append(diff>1e-12)
    return {
        'passed':not any(errors),
        'confirmation_rows':len(rows),
        'development_rows':len(dev),
        'unique_confirmation_runs':len(unique),
        'final_model_loss_checks':checks,
        'max_final_loss_scaled_difference':max_loss,
        'max_initial_loss_abs_difference':max_initial,
        'max_trajectory_loss_scaled_difference':max_trace,
        'selection_errors':selection_errors,
        'summary_errors':summary_errors,
        'protocol_hash_matches':hashlib.sha256((folder/'protocol.json').read_bytes()).hexdigest()==saved['protocol_sha256'],
        'scope':'CSV/NPZ numerical and aggregation consistency, not external replication.',
    }


def audit_nn():
    folder=ROOT/'cycloid_study'
    summary=json.loads((folder/'summary.json').read_text())
    protocol=json.loads((folder/'protocol.json').read_text())
    selections=json.loads((folder/'selected_learning_rates.json').read_text())
    rows=read_csv(folder/'confirmation.csv')
    dev=read_csv(folder/'development.csv')
    curves=read_csv(folder/'curves.csv')
    methods=protocol['activation_methods']+protocol['optimizer_methods']
    lookup={(r['task'],int(r['seed']),r['method']):r for r in rows}
    expected=len(protocol['tasks'])*len(methods)*len(protocol['confirm_seeds'])
    errors=[]
    errors.append(len(rows)!=expected or len(lookup)!=len(rows))
    errors.append(len(dev)!=len(protocol['tasks'])*len(methods)*len(protocol['learning_rates'])*len(protocol['dev_seeds']))
    selection_errors=[]
    for task in protocol['tasks']:
        for method in methods:
            candidates=[]
            for lr in protocol['learning_rates']:
                subset=[r for r in dev if r['task']==task and r['method']==method and float(r['learning_rate'])==lr]
                hit=float(np.median([float(r['validation_hit_step_capped']) for r in subset]))
                mse=float(np.median([float(r['validation_mse']) for r in subset]))
                candidates.append((hit,mse,lr))
            _,_,expected_lr=min(candidates)
            actual=selections[task][method]['learning_rate']
            if expected_lr!=actual:
                selection_errors.append([task,method,expected_lr,actual])
            for r in rows:
                if r['task']==task and r['method']==method and float(r['learning_rate'])!=actual:
                    selection_errors.append([task,method,'confirmation LR mismatch',r['seed']])
    errors.append(bool(selection_errors))
    summary_errors=[]
    for method in methods:
        subset=[r for r in rows if r['method']==method]
        k=0
        for seed in protocol['confirm_seeds']:
            speed=[];accuracy=[]
            for task in protocol['tasks']:
                a=lookup[(task,seed,method)]
                b=lookup[(task,seed,'relu')]
                speed.append((float(a['validation_hit_step_capped'])+.5)/(float(b['validation_hit_step_capped'])+.5))
                accuracy.append(float(a['test_mse'])/float(b['test_mse']))
            speed=math.prod(speed)**(1/len(speed))
            accuracy=math.prod(accuracy)**(1/len(accuracy))
            k+=int(speed<=.8 and accuracy<=1.)
        n=len(protocol['confirm_seeds'])
        alpha=.05/8
        lower=0. if k==0 else float(beta.ppf(alpha,k,n-k+1))
        upper=1. if k==n else float(beta.ppf(1-alpha,k+1,n-k))
        verdict='PASS' if lower>.5 else 'FAIL' if upper<.5 else 'UNCERTAIN'
        expected_fields={
            'runs':len(subset),
            'median_test_mse':float(np.median([float(r['test_mse']) for r in subset])),
            'validation_hits':sum(int(r['validation_hit']) for r in subset),
            'median_capped_validation_steps':float(np.median([int(r['validation_hit_step_capped']) for r in subset])),
            'success_seed_blocks':k,
            'n_seed_blocks':n,
            'adjusted_one_sided_lower':lower,
            'adjusted_one_sided_upper':upper,
            'screening_verdict':verdict,
        }
        for key,value in expected_fields.items():
            if value!=summary[method][key]:
                summary_errors.append([method,key,value,summary[method][key]])
    errors.append(bool(summary_errors))
    curve_lookup={}
    for r in curves:
        key=(r['task'],int(r['seed']),r['method'])
        curve_lookup.setdefault(key,[]).append(r)
    hit_errors=[]
    for key,r in lookup.items():
        seq=curve_lookup[key]
        if int(r['diverged']):
            expected_hit=protocol['steps']+1
        else:
            hits=[int(c['step']) for c in seq if float(c['validation_mse'])<=.1]
            expected_hit=min(hits,default=protocol['steps']+1)
        if expected_hit!=int(r['validation_hit_step_capped']):
            hit_errors.append([*key,expected_hit,r['validation_hit_step_capped']])
    errors.append(bool(hit_errors))
    # Restore the saved flattened network weights and recompute every held-out MSE.
    mod=load_module('nn_for_independent_audit',folder/'nn_experiment.py')
    max_prediction=0.;weight_checks=0
    for task in protocol['tasks']:
        archive=np.load(folder/'parts'/task/'weights.npz')
        for seed in protocol['confirm_seeds']:
            xs,ys,_=mod.make_data(task,seed)
            d=xs[0].shape[1]
            sizes=[d*mod.WIDTH,mod.WIDTH,mod.WIDTH,1]
            edges=np.cumsum([0]+sizes)
            shapes=[(d,mod.WIDTH),(mod.WIDTH,),(mod.WIDTH,),(1,)]
            for method in methods:
                flat=archive[f'{method}__{seed}']
                params=[flat[edges[i]:edges[i+1]].reshape(shapes[i]) for i in range(4)]
                act=method if method in protocol['activation_methods'] else 'relu'
                r=lookup[(task,seed,method)]
                if not int(r['diverged']):
                    predicted=float(np.mean((mod.predict(params,xs[2],act)-ys[2])**2))
                    diff=abs(predicted-float(r['test_mse']))/(1+abs(predicted))
                    max_prediction=max(max_prediction,diff)
                    errors.append(diff>1e-12)
                weight_checks+=1
    return {
        'passed':not any(errors),
        'confirmation_rows':len(rows),
        'development_rows':len(dev),
        'learning_curve_rows':len(curves),
        'unique_confirmation_runs':len(lookup),
        'selection_errors':selection_errors,
        'summary_errors':summary_errors,
        'hit_step_errors':hit_errors,
        'saved_model_checks':weight_checks,
        'max_saved_model_test_mse_scaled_difference':max_prediction,
        'scope':'CSV/NPZ numerical and aggregation consistency, not external replication.',
    }


if __name__=='__main__':
    results={}
    if (ROOT/'toy'/'summary.json').exists():
        results['toy']=audit_toy()
    if (ROOT/'cycloid_study'/'summary.json').exists():
        results['network']=audit_nn()
    (OUT/'result_audit.json').write_text(json.dumps(results,indent=2),encoding='utf8')
    print(json.dumps(results,indent=2))
