#!/usr/bin/env python3
"""Independent CSV aggregation and technical-repetition check for cascade-v002."""
from __future__ import annotations
import argparse, csv, gzip, hashlib, json, math
from pathlib import Path
import numpy as np


def cp_bound(k,n,upper):
    # Direct binomial polynomial and bisection; no project or scipy CP code.
    if upper and k==n:return 1.
    if not upper and k==0:return 0.
    cut=k if upper else k-1;target=.025 if upper else .975
    lo,hi=0.,1.
    for _ in range(90):
        p=(lo+hi)/2
        cdf=math.fsum(math.comb(n,j)*p**j*(1-p)**(n-j) for j in range(cut+1))
        if cdf>target:lo=p
        else:hi=p
    return (lo+hi)/2


def main():
    ap=argparse.ArgumentParser();ap.add_argument('--source',type=Path,required=True);ap.add_argument('--output',type=Path,required=True);args=ap.parse_args()
    src=args.source;result={};hashes=[]
    for line in (src/'SHA256SUMS').read_text().splitlines():
        wanted,name=line.split(maxsplit=1);name=name.lstrip('*');actual=hashlib.sha256((src/name).read_bytes()).hexdigest()
        assert actual==wanted;hashes.append(name)
    result['archive_hashes']={'checked':len(hashes),'all_match':True}
    folder=src/'rerun/results';summary=json.loads((folder/'summary.json').read_text())
    raw=list(csv.DictReader((folder/'metrics.csv').open()))
    ix={(r['condition'],int(r['index']),r['policy']):r for r in raw}
    assert len(ix)==len(raw)==960
    out={};harm_ids={};max_difference=0.
    def same(a,b):
        nonlocal max_difference
        max_difference=max(max_difference,float(np.max(abs(np.array(a)-np.array(b)))))
        np.testing.assert_allclose(a,b,rtol=1e-11,atol=1e-12)
    for condition,n in [('clean',192),('noise',24),('perturbed',24)]:
        out[condition]={}
        for method in ('direct','loose','strict','agreement'):
            alt=[ix[condition,i,method] for i in range(n)];base=[ix[condition,i,'direct'] for i in range(n)]
            harm=np.array([int(a['full'])==0 and int(b['full'])==1 for a,b in zip(alt,base)],int)
            gain=np.array([int(a['full'])==1 and int(b['full'])==0 for a,b in zip(alt,base)],int)
            harm_ids[condition+':'+method]=np.where(harm)[0].tolist()
            strata=[harm[j::2] for j in (0,1)]
            upper=float(np.mean([cp_bound(int(g.sum()),len(g),True) for g in strata]))
            lower=float(np.mean([cp_bound(int(g.sum()),len(g),False) for g in strata]))
            costs=np.array([[float(a['cpu']),float(b['cpu'])] for a,b in zip(alt,base)])
            ratio=float(costs[:,0].sum()/costs[:,1].sum())
            rng=np.random.default_rng(90104);sampled=np.zeros((20000,2));deltas=np.zeros(20000)
            delta=np.array([int(alt[i]['full'])-int(ix[condition,i,'loose']['full']) for i in range(n)])
            for j in (0,1):
                z=costs[j::2];idx=rng.integers(len(z),size=(20000,len(z)))
                sampled+=z[idx].mean(1)/2;deltas+=delta[j::2][idx].mean(1)/2
            intervals=np.quantile(sampled[:,0]/sampled[:,1],[.05,.95]).tolist();delta_ci=np.quantile(deltas,[.025,.975]).tolist()
            d={'n':n,'inside':sum(int(a['inside']) for a in alt),'full':sum(int(a['full']) for a in alt),'early':sum(int(a['early']) for a in alt),'harm':int(harm.sum()),'gain':int(gain.sum()),'harm_upper':upper,'harm_lower':lower,'cpu_ratio':ratio,'cpu_ratio_p05':intervals[0],'cpu_ratio_p95':intervals[1],'cpu_mean':float(costs[:,0].mean()),'cpu_quartiles':np.percentile(costs[:,0],[25,50,75]).tolist(),'delta_full_vs_loose':float(delta.mean()),'delta_ci95':delta_ci}
            for key,value in d.items():same(value,summary[condition][method][key])
            out[condition][method]=d
    primary=out['clean']['strict']
    decision='PASS' if primary['harm_upper']<.05 and primary['cpu_ratio_p95']<.9 else ('FAIL' if primary['harm_lower']>.05 or primary['cpu_ratio_p05']>.9 else 'UNCERTAIN')
    assert decision==summary['primary']
    result.update({'independent_aggregates':out,'primary':decision,'maximum_summary_numeric_difference':max_difference,'harm_indices':harm_ids})
    a=json.load(gzip.open(src/'run/results/frozen.json.gz','rt'));b=json.load(gzip.open(folder/'frozen.json.gz','rt'))
    assert len(a)==len(b)==240
    assert len({tuple(t['task']['identity']) for t in a})==240
    fit_count=0;ls_count=0;residual=0;jacobian=0;gate_count=0;max_param=0.
    for old,new in zip(a,b):
        assert old['task']==new['task']
        for name,arm in new['arms'].items():
            prior=old['arms'][name];assert arm['selected']==prior['selected']
            assert len(arm['fits'])==len(prior['fits'])==24
            ls_count+=sum(arm['initialization']['ls_by_columns'].values())
            for fa,fb in zip(prior['fits'],arm['fits']):
                assert fa['depth']==fb['depth'] and fa['id']==fb['id']
                for field in ('p','p0'):
                    av,bv=np.array(fa[field]),np.array(fb[field]);assert np.array_equal(av,bv);max_param=max(max_param,float(np.max(abs(av-bv))))
                for field in ('nfev','njev','measured_calls'):assert fa[field]==fb[field]
                fit_count+=1;residual+=fb['nfev'];jacobian+=fb['njev']
        for name,g in new['gates'].items():assert old['gates'][name]['early']==g['early'];gate_count+=1
    assert fit_count==11520 and ls_count==583680 and gate_count==720
    result['technical_repetition']={'independent_functions':240,'same_functions_used_twice':True,'matched_fit_records':fit_count,'maximum_initial_or_final_coefficient_difference':max_param,'matched_gate_records':gate_count,'ls_call_count_per_execution':ls_count,'residual_calls_per_execution':residual,'jacobian_calls_per_execution':jacobian,'scope':'saved coefficients, choices, gates, evaluation counts; CPU times intentionally differ'}
    result['limits']=['No optimization rerun in this audit.','CPU ratio aggregates stored component times and is not measured end-to-end cascade wall-clock speed.','Finite grids and a fixed synthetic family do not certify global extrapolation.','Archive hash agreement confirms integrity relative to its manifest, not an externally timestamped preregistration.']
    with args.output.open('x') as f:json.dump(result,f,indent=2,ensure_ascii=False,allow_nan=False);f.write('\n')
    print(json.dumps({'archive_hashes':result['archive_hashes'],'primary':decision,'primary_values':primary,'technical_repetition':result['technical_repetition'],'maximum_summary_numeric_difference':max_difference},indent=2))


if __name__=='__main__':main()
