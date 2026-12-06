"""Exploratory post-hoc audit of existing pilot-v002 ReLU networks.

Use only training observations to mark kink neighborhoods. Test targets
are used exclusively to score lesion/refit. Source arrays are the existing
pilot-v002 snapshots, not new independent data.
"""
from __future__ import annotations
import argparse,csv,json,hashlib
from pathlib import Path
from collections import defaultdict
import numpy as np
from .benchmark import save_json

ROOT=Path(__file__).resolve().parents[2]
def peaks(x,y):
    curvature=np.abs(np.diff(y,2))
    ids=[]
    for j in np.argsort(-curvature,kind="stable"):
        p=float(x[j+1])
        if all(abs(p-q)>.10 for q in ids):
            ids.append(p)
        if len(ids)==3:break
    return np.array(ids)

def canonical(w,b,c,d):
    if np.any(w==0):raise ValueError("zero-weight unit requires constant folding")
    t=-b/w;j=c*np.abs(w);neg=w<0
    # ReLU(t-x) = ReLU(x-t) - (x-t)
    return t,j,float(d+(j[neg]*t[neg]).sum()),float(-j[neg].sum())

def predict(x,t,j,a,b):
    return a+b*x+np.maximum(x[:,None]-t,0)@j

def near(t,p):
    return np.min(abs(t[:,None]-p[None,:]),axis=1)

def refit_error(x,y,xt,yt,t,drop):
    keep=~drop
    a=np.column_stack((np.ones(len(x)),x,np.maximum(x[:,None]-t[keep],0)))
    at=np.column_stack((np.ones(len(xt)),xt,np.maximum(xt[:,None]-t[keep],0)))
    co=np.linalg.lstsq(a,y,rcond=1e-10)[0]
    return float(np.mean((at@co-yt)**2))

def audit(arrays,out):
    if out.exists():raise FileExistsError(out)
    paths=sorted(arrays.glob("kink-holdout-*.npz"))
    if len(paths)!=10:raise ValueError("need all 10 v002 kink holdout tasks")
    data={};hashes={}
    for p in paths:
        hashes[p.name]=hashlib.sha256(p.read_bytes()).hexdigest()
        with np.load(p,allow_pickle=False) as z:
            data[p.stem]={k:z[k] for k in z.files}
    pp={k:peaks(z["train_x"],z["train_y"]) for k,z in data.items()}
    rows=[]; errors=[]
    for k,z in data.items():
        x,y,xt,yt=(z[n] for n in ("train_x","train_y","test_x","test_y"))
        for i in np.flatnonzero(np.isin(z["run_recipes"],["relu_he","relu_knots"])):
            for step in (0,25,100,300):
                w,b,c,d=(z[f"step{step}_{name}"][i] for name in ("w","b","c","d"))
                t,j,a,lin=canonical(w,b,c,d)
                original=np.maximum(x[:,None]*w+b,0)@c+d
                equiv=float(np.max(abs(original-predict(x,t,j,a,lin))))
                errors.append(equiv)
                if equiv>1e-9:raise AssertionError("canonical mismatch")
                if step==300:
                    equiv_test=float(np.max(abs(z["test_predictions"][i]-predict(xt,t,j,a,lin))))
                    if equiv_test>1e-9:raise AssertionError("stored final test prediction mismatch")
                internal=(t>=x[0])&(t<=x[-1])
                mass=abs(j)*internal
                total=float(mass.sum())
                own=near(t,pp[k])
                mask=internal&(own<=.08)
                donor=[near(t,pp[l]) for l in pp if l!=k]
                frac=float(mass[mask].sum()/total) if total else 0.
                donor_frac=float(np.mean([mass[(dd<=.08)&internal].sum()/total for dd in donor])) if total else 0.
                # Drop all internal units in the marked neighborhoods; comparison
                # uses the same number of internal units nearest each donor.
                base_err=float(np.mean((predict(xt,t,j,a,lin)-yt)**2))
                full=refit_error(x,y,xt,yt,t,np.zeros(len(t),bool))
                actual=refit_error(x,y,xt,yt,t,mask)
                ds=[]; ratio=[]
                for dd in donor:
                    eligible=np.flatnonzero(internal)
                    idx=eligible[np.argsort(dd[eligible],kind="stable")[:mask.sum()]]
                    ctrl=np.zeros(len(t),bool);ctrl[idx]=True
                    ds.append(refit_error(x,y,xt,yt,t,ctrl))
                    ratio.append(float(mass[ctrl].sum()/total) if total else 0.)
                rows.append({"task":k,"recipe":str(z["run_recipes"][i]),"seed":int(z["run_seeds"][i]),"step":step,
                    "internal_units":int(internal.sum()),"removed_units":int(mask.sum()),
                    "own_jump_mass_fraction":frac,"donor_jump_mass_fraction":donor_frac,
                    "count_matched_donor_jump_mass_fraction":float(np.mean(ratio)),
                    "original_nmse":base_err,"full_refit_nmse":full,"own_removed_refit_nmse":actual,
                    "donor_removed_refit_nmse":float(np.mean(ds)),
                    "max_canonical_training_error":equiv})
    if len(rows)!=320:raise AssertionError(len(rows))
    out.mkdir(parents=True)
    with (out/"metrics.csv").open("x",newline="") as h:
        writer=csv.DictWriter(h,fieldnames=list(rows[0]));writer.writeheader();writer.writerows(rows)
    # Four seeds averaged within each independent task; summarize task-level
    # medians. Donor lesions may overlap the actual neighborhood and match
    # counts, not magnitudes; this is exploratory, not a significance test.
    summaries={}
    for rec in ("relu_he","relu_knots"):
        for step in (0,25,100,300):
            sel=[r for r in rows if r["recipe"]==rec and r["step"]==step]
            groups=defaultdict(list)
            for r in sel:groups[r["task"]].append(r)
            def tm(fn):return [float(np.mean([fn(r) for r in g])) for g in groups.values()]
            def med(fn):return float(np.median(tm(fn)))
            summaries[f"{rec}@{step}"]={
                "own_mass_median":med(lambda r:r["own_jump_mass_fraction"]),
                "donor_mass_median":med(lambda r:r["donor_jump_mass_fraction"]),
                "own_minus_donor_mass_median":med(lambda r:r["own_jump_mass_fraction"]-r["donor_jump_mass_fraction"]),
                "lesion_own_nmse_median":med(lambda r:r["own_removed_refit_nmse"]),
                "lesion_donor_nmse_median":med(lambda r:r["donor_removed_refit_nmse"]),
                "lesion_own_minus_donor_median":med(lambda r:r["own_removed_refit_nmse"]-r["donor_removed_refit_nmse"]),
                "full_refit_nmse_median":med(lambda r:r["full_refit_nmse"]),
                "tasks_own_lesion_worse_than_donor":sum(v>0 for v in tm(lambda r:r["own_removed_refit_nmse"]-r["donor_removed_refit_nmse"])),
                "tasks_own_mass_larger_than_donor":sum(v>0 for v in tm(lambda r:r["own_jump_mass_fraction"]-r["donor_jump_mass_fraction"])),
                "removed_units_median":med(lambda r:r["removed_units"])}
    result={"status":"exploratory_posthoc","n_tasks":10,"n_seeds":4,"n_rows":len(rows),
            "source_snapshot_sha256":hashes,"radius":.08,"peak_separation":.10,"max_canonical_error":max(errors),
            "aggregates":summaries,"limitations":["synthetic kink tasks already examined in pilot-v002","peak locations estimated from training data, fixed radius is post-hoc","donors from other nine tasks; lesion count matched, not jump mass or position; may overlap","refitting canonical hinges plus affine skip tests functional recoverability, not original network topology","no independent transfer or repeated motif discovery established"]}
    save_json(out/"summary.json",result)
    print(json.dumps(result,indent=2))
def main():
    p=argparse.ArgumentParser();p.add_argument("--arrays",required=True,type=Path);p.add_argument("--out",required=True,type=Path);a=p.parse_args();audit(a.arrays,a.out)
if __name__=="__main__":main()
