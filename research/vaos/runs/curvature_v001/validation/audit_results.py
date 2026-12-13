"""Audit saved curvature-study models and statistics; never modify source results."""
from __future__ import annotations
import os
os.environ['OPENBLAS_NUM_THREADS']='1'
import sys
sys.dont_write_bytecode=True
import csv
import hashlib
import importlib.util
import json
import math
from pathlib import Path
import numpy as np
from scipy.stats import beta
from threadpoolctl import threadpool_limits

HERE=Path(__file__).resolve().parent
ROOT=HERE.parent
sys.path.insert(0,str(ROOT))
spec=importlib.util.spec_from_file_location('audit_network',ROOT/'network.py')
net=importlib.util.module_from_spec(spec)
spec.loader.exec_module(net)


def csv_rows(path):
    with open(path,newline='') as f:return list(csv.DictReader(f))


def same_number(a,b,rtol=1e-12,atol=1e-14):
    return abs(float(a)-float(b))<=atol+rtol*max(abs(float(a)),abs(float(b)))


def main():
    protocol=json.loads((ROOT/'protocol.json').read_text())
    selection=json.loads((ROOT/'selection.json').read_text())
    summary=json.loads((ROOT/'summary.json').read_text())
    environment=json.loads((ROOT/'environment.json').read_text())
    implementation=json.loads((HERE/'implementation_checks.json').read_text())
    dev=csv_rows(ROOT/'development.csv')
    rows=csv_rows(ROOT/'confirmation.csv')
    curves=csv_rows(ROOT/'curves.csv')
    cases=csv_rows(ROOT/'case_results.csv')
    blocks=csv_rows(ROOT/'seed_blocks.csv')
    errors=[]
    def check(condition,description):
        if not condition:errors.append(description)
    methods=protocol['methods'];tasks=protocol['fixed_task_types'];seeds=protocol['confirmation_seeds']
    expected_dev=len(tasks)*len(protocol['development_seeds'])*sum(len(protocol['configurations'][m]) for m in methods)
    expected_confirm=len(tasks)*len(seeds)*len(methods)*protocol['confirmation_timing_repeats']
    lookup={(r['task'],int(r['seed']),r['method'],int(r['repeat'])):r for r in rows}
    check(len(dev)==expected_dev,'development row count')
    check(len(rows)==expected_confirm,'confirmation row count')
    check(len(lookup)==len(rows),'duplicate confirmation identifier')
    check(len({(r['task'],r['seed'],r['method'],r['configuration']) for r in dev})==len(dev),'duplicate development identifier')
    for filename in ('protocol','selection'):
        actual=hashlib.sha256((ROOT/(filename+'.json')).read_bytes()).hexdigest()
        recorded=(ROOT/(filename+'.sha256')).read_text().split()[0]
        check(actual==recorded,filename+' recorded hash')
    source_hash=hashlib.sha256((ROOT/'network.py').read_bytes()).hexdigest()
    check(source_hash==environment['source_sha256'],'source unchanged since development start')
    check(source_hash==implementation['source_sha256'],'source matches numerical validation')
    check(not(set(protocol['development_seeds'])&set(seeds)),'development-confirmation seed overlap')
    reference_hash=hashlib.sha256((ROOT/'reference_network_v001.py').read_bytes()).hexdigest()
    check(reference_hash==protocol['source_reference_sha256'],'copied reference source hash')

    # Independently select configurations and taskwise control from development only.
    independent_selected={};independent_control={}
    for task in tasks:
        independent_selected[task]={}
        for method in methods:
            alternatives=[]
            for config in protocol['configurations'][method]:
                subset=[r for r in dev if r['task']==task and r['method']==method and float(r['configuration'])==config]
                check(len(subset)==len(protocol['development_seeds']),f'dev grid size {task}/{method}/{config}')
                metric=(float(np.median([float(r['capped_hit_seconds']) for r in subset])),
                        float(np.median([float(r['scored_validation_mse']) for r in subset])),config)
                alternatives.append(metric)
            chosen=min(alternatives)
            independent_selected[task][method]=chosen
            actual=selection['selected'][task][method]
            check(chosen[2]==actual['configuration'],f'configuration selection {task}/{method}')
            check(same_number(chosen[0],actual['median_capped_hit_seconds']),f'dev time selection score {task}/{method}')
            check(same_number(chosen[1],actual['median_final_validation_mse']),f'dev MSE selection score {task}/{method}')
        selected_control=min(protocol['controls'],key=lambda m:(*independent_selected[task][m][:2],m))
        independent_control[task]=selected_control
        check(selected_control==selection['best_control'][task],f'best control selection {task}')

    # Actual deterministic randomization order, initialization identity and budget integrity.
    expected_order=[]
    for task_id,task in enumerate(tasks):
        for seed in seeds:
            for repeat in range(protocol['confirmation_timing_repeats']):
                order=np.random.default_rng(np.random.SeedSequence([651201,task_id,seed,repeat])).permutation(methods)
                expected_order.extend((task,seed,str(m),repeat) for m in order)
    for order,r in enumerate(rows):
        key=(r['task'],int(r['seed']),r['method'],int(r['repeat']))
        check(order==int(r['execution_order']) and key==expected_order[order],f'confirmation ordering {order}')
        chosen=selection['selected'][r['task']][r['method']]['configuration']
        check(float(r['configuration'])==chosen,f'confirmation configuration {key}')
        budget=float(r['budget_seconds']);committed=float(r['last_committed_seconds']);wall=float(r['wall_seconds'])
        check(committed<=budget,f'late committed model {key}')
        check(committed<=wall+1e-12,f'commit after recorded wall {key}')
        check(same_number(float(r['overshoot_seconds']),max(0.,wall-budget)),f'overshoot arithmetic {key}')
        if int(r['hit']):
            check(0<=float(r['hit_seconds'])<=committed<=budget,f'invalid hit time {key}')
            check(same_number(r['hit_seconds'],r['capped_hit_seconds']),f'hit cap mismatch {key}')
        else:check(same_number(r['capped_hit_seconds'],budget),f'failure cap mismatch {key}')
        check(int(r['accepted_updates'])<=int(r['iterations_completed'])<=int(r['iterations_attempted']),f'iteration counter order {key}')
        if int(r['numerical_failure']):
            check(int(r['hit'])==0 and float(r['scored_test_mse'])==1e12 and float(r['scored_validation_mse'])==1e12,
                  f'numerical failure scoring {key}')
    max_initial_difference=0.
    for task in tasks:
        for seed in seeds:
            selected=[r for r in rows if r['task']==task and int(r['seed'])==seed]
            for field in ('initial_train_mse','initial_validation_mse','target_mean','target_scale'):
                values=[float(r[field]) for r in selected]
                difference=max(values)-min(values)
                max_initial_difference=max(max_initial_difference,difference)
                check(difference==0,f'initialization or normalization mismatch {task}/{seed}/{field}')

    # Validate first hitting times against committed learning-curve entries.
    curve_lookup={}
    for c in curves:
        key=(c['task'],int(c['seed']),c['method'],int(c['repeat']))
        curve_lookup.setdefault(key,[]).append(c)
        if int(c['committed']):
            check(float(c['elapsed_seconds'])<=protocol['budget_seconds'],f'late curve entry {key}')
    for key,r in lookup.items():
        candidates=[c for c in curve_lookup[key] if int(c['committed']) and float(c['validation_mse'])<=protocol['validation_target_mse']]
        if not int(r['numerical_failure']):
            check(bool(candidates)==bool(int(r['hit'])),f'hit presence vs curves {key}')
            if candidates:
                earliest=min(float(c['elapsed_seconds']) for c in candidates)
                check(same_number(earliest,r['hit_seconds']),f'first hit vs curves {key}')

    # Recompute original train/validation/test MSE for every saved coefficient vector.
    max_saved_mse_difference=0.;model_checks=0
    archives={task:np.load(ROOT/'saved_models'/(task+'.npz')) for task in tasks}
    with threadpool_limits(limits=1):
        for task in tasks:
            for seed in seeds:
                xs,ys,w0,normalization=net.prepare(task,seed)
                for method in methods:
                    for repeat in range(protocol['confirmation_timing_repeats']):
                        key=(task,seed,method,repeat);r=lookup[key]
                        w=archives[task][f'{method}__{seed}__{repeat}']
                        check(len(w)==int(r['parameter_count']),f'saved coefficient count {key}')
                        for x,y,field in zip(xs,ys,('final_train_mse','final_validation_mse','final_test_mse')):
                            measured=float(np.mean((net.predict(w,x)-y)**2))
                            difference=abs(measured-float(r[field]))/(1+abs(measured))
                            max_saved_mse_difference=max(max_saved_mse_difference,difference)
                            check(difference<1e-12,f'saved model MSE {key}/{field}')
                        model_checks+=1

        # Replay one high-dimensional case per method; timing is explicitly disabled.
        replays=[]
        for method in methods:
            task='interaction8';seed=seeds[0];repeat=0
            r=lookup[(task,seed,method,repeat)]
            row,w,_,_=net.fit(task,seed,method,float(r['configuration']),repeat=repeat,
                             fixed_steps=int(r['iterations_completed']))
            stored=archives[task][f'{method}__{seed}__{repeat}']
            difference=float(np.max(abs(w-stored)))
            check(difference<1e-10*(1+float(np.max(abs(stored)))),f'deterministic prefix {method}')
            replays.append({'task':task,'seed':seed,'method':method,'repeat':repeat,
                            'completed_iterations':int(r['iterations_completed']),
                            'max_parameter_difference':difference,
                            'test_mse_difference':abs(row['final_test_mse']-float(r['final_test_mse']))})

    # Two-repeat aggregation without using the production summarize implementation.
    aggregate={}
    for task in tasks:
        for seed in seeds:
            for method in methods:
                rr=[lookup[(task,seed,method,repeat)] for repeat in range(protocol['confirmation_timing_repeats'])]
                entry={'time':float(np.median([float(r['capped_hit_seconds']) for r in rr])),
                       'test':float(np.median([float(r['scored_test_mse']) for r in rr])),
                       'hit':int(all(int(r['hit']) for r in rr)),
                       'failure':bool(any(int(r['numerical_failure']) for r in rr))}
                aggregate[(task,seed,method)]=entry
    check(len(cases)==len(aggregate),'aggregated case count')
    for c in cases:
        key=(c['task'],int(c['seed']),c['method']);a=aggregate[key]
        check(same_number(c['capped_hit_seconds'],a['time']) and same_number(c['test_mse'],a['test'])
              and int(c['hit'])==a['hit'] and bool(int(c['failure']))==a['failure'],f'two-repeat aggregation {key}')
    block_lookup={(b['method'],int(b['seed'])):b for b in blocks}
    successes={};bounds={}
    for method in methods:
        count=0;paired_time=[];paired_error=[]
        for seed in seeds:
            ratios=[];error_ratios=[];hits=basehits=0;failure=False
            for task in tasks:
                a=aggregate[(task,seed,method)];b=aggregate[(task,seed,independent_control[task])]
                ratios.append((a['time']+1e-6)/(b['time']+1e-6))
                error_ratios.append(max(a['test'],1e-15)/max(b['test'],1e-15))
                hits+=a['hit'];basehits+=b['hit'];failure=failure or a['failure']
            speed=math.prod(ratios)**.25;error=math.prod(error_ratios)**.25
            success=int(speed<=.8 and error<=1 and hits>=basehits and not failure)
            count+=success;paired_time.extend(ratios);paired_error.extend(error_ratios)
            saved=block_lookup[(method,seed)]
            check(same_number(saved['geometric_time_ratio'],speed) and same_number(saved['geometric_test_error_ratio'],error)
                  and int(saved['success'])==success and int(saved['candidate_hits'])==hits and int(saved['baseline_hits'])==basehits,
                  f'seed-block aggregate {method}/{seed}')
        n=len(seeds);alpha=.05/4
        lower=0. if count==0 else float(beta.ppf(alpha,count,n-count+1))
        upper=1. if count==n else float(beta.ppf(1-alpha,count+1,n-count))
        verdict='PASS' if lower>.5 else 'FAIL' if upper<.5 else 'UNCERTAIN'
        saved=summary['methods'][method]
        check(saved['successful_seed_blocks']==count and saved['n_seed_blocks']==n,f'success counts {method}')
        check(same_number(saved['adjusted_one_sided_lower'],lower) and same_number(saved['adjusted_one_sided_upper'],upper),f'exact CP bounds {method}')
        check(saved['verdict']==(verdict if method in protocol['curvature_candidates'] else 'CONTROL'),f'verdict {method}')
        check(same_number(saved['paired_capped_time_ratio_median'],np.median(paired_time))
              and same_number(saved['paired_test_mse_ratio_median'],np.median(paired_error)),f'paired medians {method}')
        successes[method]=count;bounds[method]={'lower':lower,'upper':upper,'verdict':saved['verdict']}
    check(summary['best_control']==independent_control,'summary best controls')
    result={'passed':not errors,'errors':errors,'development_records':len(dev),'confirmation_records':len(rows),
            'distinct_confirmation_records':len(lookup),'learning_curve_records':len(curves),
            'two_repeat_cases':len(cases),'statistical_seed_blocks':len(seeds),
            'all_saved_models_reconstructed':model_checks,
            'maximum_saved_model_mse_scaled_difference':max_saved_mse_difference,
            'maximum_initialization_difference':max_initial_difference,
            'deterministic_prefix_replays':replays,
            'independently_selected_controls':independent_control,
            'independent_success_counts':successes,'independent_exact_bounds':bounds,
            'maximum_committed_seconds':max(float(r['last_committed_seconds']) for r in rows),
            'maximum_overshoot_seconds':max(float(r['overshoot_seconds']) for r in rows),
            'scope':'Same-environment saved-output audit and deterministic prefix replay; wall timings are not reproduced and no external replication is claimed.'}
    (HERE/'result_audit.json').write_text(json.dumps(result,indent=2))
    print(json.dumps(result,indent=2))


if __name__=='__main__':main()
