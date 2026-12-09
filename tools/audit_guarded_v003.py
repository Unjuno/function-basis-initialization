#!/usr/bin/env python3
"""Independent raw-table review for the frozen guarded-cascade-v003 run."""
import argparse,csv,gzip,hashlib,json,math
from pathlib import Path
import numpy as np

def h(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def cp(k,n,upper):
    if (not upper) and k==0:return 0.
    if upper and k==n:return 1.
    cut=k if upper else k-1;target=.025 if upper else .975;lo=0.;hi=1.
    for _ in range(80):
        v=(lo+hi)/2;c=math.fsum(math.comb(n,j)*v**j*(1-v)**(n-j) for j in range(cut+1))
        if c>target:lo=v
        else:hi=v
    return (lo+hi)/2

def main():
    ap=argparse.ArgumentParser();ap.add_argument('--experiment',type=Path,required=True);ap.add_argument('--output',type=Path,required=True);a=ap.parse_args();p=a.experiment/'results'
    pre=json.loads((p/'pre_run.json').read_text());seal=json.loads((p/'seal.json').read_text());summary=json.loads((p/'summary.json').read_text());q=pre['config']
    assert all(h(a.experiment/name)==val for name,val in pre['source_sha256'].items())
    assert h(p/'frozen.json.gz')==seal['frozen_sha256'] and h(p/'pre_run.json')==seal['pre_run_sha256'] and h(p/'metrics.csv')==summary['metrics_sha256']
    raw=list(csv.DictReader((p/'metrics.csv').open()));ix={(z['condition'],z['layout'],z['policy'],int(z['index'])):z for z in raw}
    expected={(c,l,m,i) for c,n in q['counts'].items() for l in ('interior','mixed') for m in ('direct','strict') for i in range(n)}
    assert len(raw)==len(ix)==960 and set(ix)==expected
    for r in raw:
        assert int(r['observations_per_policy'])==192 and int(r['physical_observation_union'])==288
        assert all(math.isfinite(float(v)) for k,v in r.items() if k.endswith(('_rmse','_max')))
        good=lambda key:float(r[key+'_rmse'])<=q['rmse_threshold'] and float(r[key+'_max'])<=q['max_error_threshold']
        assert int(r['inside'])==int(good('validation') and good('inner'))
        assert int(r['full'])==int(good('validation') and good('inner') and good('outer'))
    values={};maxdiff=0.
    for condition,n in q['counts'].items():
        values[condition]={}
        for layout in ('interior','mixed'):
            rr=[ix[condition,layout,'strict',i] for i in range(n)];base=[ix[condition,layout,'direct',i] for i in range(n)]
            harms=np.array([int(b['full']) and not int(r['full']) for r,b in zip(rr,base)],int)
            gains=np.array([int(r['full']) and not int(b['full']) for r,b in zip(rr,base)],int)
            lo=np.mean([cp(int(ha.sum()),len(ha),False) for ha in (harms[::2],harms[1::2])]);hi=np.mean([cp(int(ha.sum()),len(ha),True) for ha in (harms[::2],harms[1::2])])
            pairs=np.array([[int(r['nfev']),int(b['nfev'])] for r,b in zip(rr,base)],float)
            rng=np.random.default_rng(q['bootstrap_seed']);samples=np.zeros((q['bootstrap_draws'],2))
            for parity in (0,1):
                z=pairs[parity::2];ids=rng.integers(len(z),size=(q['bootstrap_draws'],len(z)));samples+=z[ids].mean(1)/2
            ci=np.quantile(samples[:,0]/samples[:,1],[.05,.95]);point=pairs[:,0].sum()/pairs[:,1].sum()
            actual=np.r_[lo,hi,point,ci];s=summary['conditions'][condition][layout]['strict'];wanted=np.r_[s['harm_lower'],s['harm_upper'],s['residual_calls']['ratio'],s['residual_calls']['p05'],s['residual_calls']['p95']]
            maxdiff=max(maxdiff,float(np.max(abs(actual-wanted))));np.testing.assert_allclose(actual,wanted,rtol=1e-12,atol=1e-12)
            values[condition][layout]={'n':n,'direct_full':sum(int(b['full']) for b in base),'strict_full':sum(int(r['full']) for r in rr),'early':sum(int(r['early']) for r in rr),'harm':int(harms.sum()),'gain':int(gains.sum()),'harm_lower':float(lo),'harm_upper':float(hi),'residual_call_ratio':float(point),'residual_call_p05':float(ci[0]),'residual_call_p95':float(ci[1])}
    v=values['clean']['mixed'];decision='PASS' if v['harm_upper']<q['harm_margin'] and v['residual_call_p95']<q['residual_call_ratio_margin'] else ('FAIL' if v['harm_lower']>q['harm_margin'] or v['residual_call_p05']>q['residual_call_ratio_margin'] else 'UNCERTAIN')
    assert decision==summary['primary']['decision']
    frozen=json.load(gzip.open(p/'frozen.json.gz','rt'));identities={tuple(o['task']['identity']) for o in frozen};assert len(frozen)==len(identities)==240
    assert all(t['num_threads']==1 for o in frozen for t in o['worker_blas'] if t['user_api']=='blas')
    fits=[f for o in frozen for arm in o['arms'].values() for f in arm['fits']];ls=sum(sum(arm['initialization']['ls_by_columns'].values()) for o in frozen for arm in o['arms'].values())
    assert len(fits)==11520 and ls==583680
    assert all(1<=f['nfev']<=80 and f['nfev']==f['measured_calls']['residual'] and f['njev']==f['measured_calls']['jacobian'] for f in fits)
    result={'status':'PASS','primary_recomputed':decision,'cohorts':values,'maximum_summary_difference':maxdiff,'source_and_output_hashes_match':True,'functions':len(frozen),'metric_rows':len(raw),'nonlinear_fits':len(fits),'initialization_ls_calls':ls,'workers_blas1_verified':True,'all_row_success_flags_recomputed':True,'scope':'Independent CSV aggregate, finite-sample CP, count bootstrap, coverage and source/output hash review; coefficient prediction replay is handled by separate verifier.'}
    with a.output.open('x') as f:json.dump(result,f,indent=2,allow_nan=False);f.write('\n')
    print(json.dumps(result,indent=2))
if __name__=='__main__':main()
