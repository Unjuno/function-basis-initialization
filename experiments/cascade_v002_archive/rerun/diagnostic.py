"""Post-hoc sensitivity analysis. NOT part of the locked primary gate."""
import run, nested_init as b
import numpy as np, json,gzip,csv
from pathlib import Path
R=Path(__file__).resolve().parent

def main():
    objs=json.load(gzip.open(R/'results/frozen.json.gz','rt'))
    rows=[]
    for o in objs:
        if o['task']['condition']!='clean':continue
        t=o['task'];d=run.data(t,True);D=o['arms']['direct'];S=o['arms']['staged_random'];f=run.selected(S);p=np.array(f['p']);rr=max(b.risk(f['val']),b.risk(f['train']))
        x=np.r_[d['x'],d['xv']]; xx=d['xo'];_,J=b.predict(p,x,True);_,K=b.predict(p,xx,True)
        U,s,Vh=np.linalg.svd(J,full_matrices=False)
        # Reject numerical rank deficiency instead of silently ignoring null directions.
        rank=int(np.sum(s>1e-12*s[0]));amp=mx=score=None
        if rank==J.shape[1]:
            W=(K@Vh.T)/s; amp=float(np.linalg.norm(W,2)*np.sqrt(len(x)/len(xx)));mx=float(np.max(np.linalg.norm(W,axis=1))*np.sqrt(len(x)))
            # Heuristic uses training residual only; not a certified parameter perturbation radius.
            score=float(max(amp*b.risk(f['train']),mx*f['train'][0]/.05))
        def passed(a):return int(all(b.risk(b.errors(b.predict(run.selected(a)['p'],d[x]),d[y]))<=1 for x,y in [('xv','yv'),('xt','yt'),('xo','yo')]))
        rows.append(dict(index=t['index'],risk=rr,rank=rank,condition_number=float(s[0]/s[-1]) if s[-1]>0 else None,amplification_rms=amp,amplification_max=mx,score=score,direct_pass=passed(D),staged_pass=passed(S),direct_cpu=D['cpu_seconds'],staged_cpu=S['cpu_seconds'],agreement_n=o['gates']['agreement']['n_good'],agreement_disagreement=o['gates']['agreement']['disagreement_risk']))
    schemes={'strict_.2':lambda a:a['risk']<=.2,'risk_.01':lambda a:a['risk']<=.01,'linear_amp_1':lambda a:a['risk']<=.2 and a['score'] is not None and a['score']<=1.}
    out={}
    for name,fn in schemes.items():
        e=[fn(a) for a in rows];full=[a['staged_pass'] if k else a['direct_pass'] for a,k in zip(rows,e)];out[name]=dict(early=sum(e),full=sum(full),harm=sum(a['direct_pass'] and not z for a,z in zip(rows,full)),estimated_ratio_excluding_gate_overhead=sum(a['staged_cpu']+(not k)*a['direct_cpu'] for a,k in zip(rows,e))/sum(a['direct_cpu'] for a in rows),accepted_indices=[a['index'] for a,k in zip(rows,e) if k])
    harms=[a for a in rows if a['risk']<=.2 and a['direct_pass'] and not a['staged_pass']];out['strict_harms']=harms;out['rank_deficient']=sum(a['rank']<11 for a in rows);out['note']='All thresholds for the new diagnostics were chosen after seeing the confirmation set. No independent validation; local sensitivity, not extrapolation proof.'
    with (R/'results/sensitivity.csv').open('w',newline='') as f:w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
    (R/'results/sensitivity.json').write_text(json.dumps(out,indent=2,allow_nan=False)+'\n')
    print({k:{kk:vv for kk,vv in v.items() if kk!='accepted_indices'} if isinstance(v,dict) else v for k,v in out.items() if k!='strict_harms'})
if __name__=='__main__':main()
