"""Frozen relative-log-error selection and matched-factor diagnostics for v002."""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
import time
from collections import Counter
from pathlib import Path

import numpy as np

from .benchmark import digest, save_json, implementation_identity, environment, fit_task
from .model import initialize, forward, SINE, TANH
from .tasks import make_manifest, task_data, describe_training

ROOT = Path(__file__).resolve().parents[2]
SELECTOR_CONFIG = ROOT / "configs/selector_v002.json"
BENCHMARK_CONFIG = ROOT / "configs/pilot_v002.json"

def load(path):
    return json.loads(Path(path).read_text())

def hashfile(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()

def source_identity():
    return {"v001_numerics": implementation_identity(),
            "v002_source": hashfile(__file__),
            "selector_config": hashfile(SELECTOR_CONFIG),
            "benchmark_config": hashfile(BENCHMARK_CONFIG)}

def features(task, config):
    d = task_data(task, config)
    return describe_training(d["train_x"], d["train_y"])[0]

def matrix(path, tasks, config, metric):
    with Path(path).open(newline="") as h:
        rows = list(csv.DictReader(h))
    ids = [t["task_id"] for t in tasks]
    recipes, seeds = config["recipes"], config["initialization_seeds"]
    index = {(r["task_id"], r["recipe"], int(r["seed"])): r for r in rows}
    expected = {(t, r, s) for t in ids for r in recipes for s in seeds}
    if len(index) != len(rows) or set(index) != expected:
        raise ValueError("duplicate, missing or unexpected trial")
    e = np.array([[[float(index[t,r,s][metric]) for s in seeds] for r in recipes] for t in ids])
    if not np.all(np.isfinite(e)) or np.any(e < 0):
        raise ValueError("nonfinite or negative metrics")
    for t in tasks:
        for r in recipes:
            for s in seeds:
                row=index[t["task_id"],r,s]
                if row["family"] != t["family"] or row["split"] != t["split"] or row["status"] not in ("ok","diverged"):
                    raise ValueError("row metadata mismatch")
                if row["status"] == "diverged" and metric in ("validation_nmse","test_nmse") and float(row[metric]) != config["divergence_penalty"]:
                    raise ValueError("failure penalty mismatch")
                if t["split"] == "development" and row["test_nmse"] != "":
                    raise ValueError("development test error must be blank")
    return e, Counter(r["status"] for r in rows)

def fit(x, y, spec):
    """Only training fold features and development validation log-losses."""
    x,y = np.asarray(x),np.asarray(y)
    mu = x.mean(0)
    sd = np.maximum(x.std(0), 1e-12)
    z = (x-mu)/sd
    base = int(np.argmin(y.mean(0)))
    # Model relative errors, not absolute task difficulty. Baseline relative target = 0.
    rel = y-y[:,base,None]
    model = {"spec":spec,"mean":mu.tolist(),"std":sd.tolist(),"base":base,
             "mean_relative":rel.mean(0).tolist()}
    if spec["method"]=="ridge":
        intercept=rel.mean(0)
        w=np.linalg.solve(z.T@z+spec["alpha"]*np.eye(z.shape[1]),z.T@(rel-intercept))
        model["coef"]=w.tolist()
    elif spec["method"]=="knn":
        model.update(z=z.tolist(),relative=rel.tolist())
    elif spec["method"]!="fixed":
        raise ValueError("unknown method")
    return model

def predict(model, x):
    spec=model["spec"]; base=model["base"]
    z=(np.asarray(x)-np.asarray(model["mean"]))/np.asarray(model["std"])
    if spec["method"]=="fixed": return base
    if spec["method"]=="ridge":
        score=np.asarray(model["mean_relative"])+z@np.asarray(model["coef"])
    else:
        d=np.sum((np.asarray(model["z"])-z)**2,axis=1)
        k=min(spec["neighbors"],len(d))
        ids=np.argsort(d,kind="stable")[:k]
        score=np.asarray(model["relative"])[ids].mean(0)
    best=int(np.argmin(score))
    return best if score[best] < -spec["margin"] else base

def candidates(q):
    return ([{"method":"fixed","margin":0.0}] +
        [{"method":"ridge","alpha":a,"margin":m} for a in q["ridge_alphas"] for m in q["log_gain_margins"]] +
        [{"method":"knn","neighbors":k,"margin":m} for k in q["knn_neighbors"] for m in q["log_gain_margins"]])

def folds_for(tasks,n):
    """Round-robin within family, based on manifest order, never on errors."""
    seen=Counter(); folds=[]
    for t in tasks:
        f=t["family"]; folds.append(seen[f]%n); seen[f]+=1
    return np.array(folds)

def cv_select(x,y,tasks,q):
    folds=folds_for(tasks,q["folds"])
    results=[]
    for spec in candidates(q):
        delta=np.empty(len(x)); switched=0
        for fold in range(q["folds"]):
            tr=folds!=fold; va=~tr
            model=fit(x[tr],y[tr],spec)
            for i in np.flatnonzero(va):
                j=predict(model,x[i]); b=model["base"]
                delta[i]=y[i,j]-y[i,b]; switched+=int(j!=b)
        # Equal number of development functions in each family.
        mean=float(delta.mean())
        results.append({"spec":spec,"mean_log_ratio":mean,"relative_improvement":float(-np.expm1(mean)),
                        "switches":switched,"fold_log_ratios":[float(delta[folds==f].mean()) for f in range(q["folds"])]})
    best=min(range(len(results)),key=lambda j:(results[j]["mean_log_ratio"],j))
    selected=best if results[best]["relative_improvement"]>=q["cv_min_improvement"] else 0
    return selected,results,folds

def freeze(out):
    cfg,q=load(BENCHMARK_CONFIG),load(SELECTOR_CONFIG)
    manifest=make_manifest(cfg)
    if digest(load(out/"manifest.json"))!=digest(manifest) or digest(load(out/"config.json"))!=digest(cfg):
        raise ValueError("manifest/config mismatch")
    if (out/"holdout").exists() or (out/"frozen_v002.json").exists():
        raise FileExistsError("freeze must precede holdout; never overwrite")
    dev=[t for t in manifest if t["split"]=="development"]
    old=load(ROOT/"results/pilot_v001/manifest.json")
    if set(tuple(t["identity"]) for t in old)&set(tuple(t["identity"]) for t in manifest):
        raise ValueError("v001 identity overlap")
    path=out/"development/metrics.csv"
    e,status=matrix(path,dev,cfg,"validation_nmse")
    receipt=load(out/"development/completion.json")
    if receipt["fits"]!=e.size or receipt["manifest_sha256"]!=digest(manifest) or receipt["config_sha256"]!=digest(cfg) or receipt["selector_sha256"]!=digest(load(out/"selector.json")) or receipt["implementation"]!=implementation_identity():
        raise ValueError("development receipt mismatch")
    x=np.array([features(t,cfg) for t in dev]); y=np.log(np.median(e,axis=2)+cfg["error_floor"])
    j,results,folds=cv_select(x,y,dev,q)
    model=fit(x,y,results[j]["spec"])
    frozen={"experiment_id":"pilot-v002","source":source_identity(),"config_sha256":digest(cfg),
            "manifest_sha256":digest(manifest),"development_metrics_sha256":hashfile(path),
            "development_receipt_sha256":hashfile(out/"development/completion.json"),
            "legacy_selector_sha256":hashfile(out/"selector.json"),"development_status":dict(status),
            "development_ids":[t["task_id"] for t in dev],"folds":folds.tolist(),
            "cv_results":results,"chosen_index":j,"model":model}
    # Record each choice before any holdout training. Only training observations are inputs.
    choices={}
    for t in manifest:
        if t["split"]!="holdout": continue
        f=features(t,cfg); c=predict(model,f)
        choices[t["task_id"]]={"recipe":cfg["recipes"][c],"features":f.tolist()}
    frozen["choices"]=choices
    save_json(out/"frozen_v002.json",frozen)
    print(json.dumps({"selected":results[j],"best_cv":max(results,key=lambda a:a["relative_improvement"]),
                      "fixed":cfg["recipes"][model["base"]],"holdout_choice_counts":dict(Counter(c["recipe"] for c in choices.values()))},indent=2))

def comparison(a,b,families,cfg,q,primary=False):
    floor=cfg["error_floor"]
    delta=np.log((np.asarray(a)+floor)/(np.asarray(b)+floor))
    groups=[delta[np.array(families)==f] for f in cfg["families"]]
    point=float(-np.expm1(np.mean([g.mean() for g in groups])))
    rng=np.random.default_rng(q["bootstrap_seed"])
    sims=np.mean([g[rng.integers(len(g),size=(q["bootstrap_replicates"],len(g)))].mean(1) for g in groups],axis=0)
    lo,hi=np.percentile(-np.expm1(sims),[2.5,97.5])
    threshold=q["practical_improvement"]
    return {"relative_improvement":point,"ci95":[float(lo),float(hi)],"decision":("PASS" if lo>threshold else "FAIL" if hi<threshold else "UNCERTAIN") if primary else "EXPLORATORY",
            "wins":int(np.sum(delta< -1e-12)),"ties":int(np.sum(abs(delta)<=1e-12)),"losses":int(np.sum(delta>1e-12)),
            "group_improvements":{f:float(-np.expm1(g.mean())) for f,g in zip(cfg["families"],groups)}}

def verified(out):
    cfg,q=load(BENCHMARK_CONFIG),load(SELECTOR_CONFIG)
    f=load(out/"frozen_v002.json"); manifest=make_manifest(cfg)
    if f["source"]!=source_identity() or f["config_sha256"]!=digest(cfg) or f["manifest_sha256"]!=digest(manifest):
        raise ValueError("frozen source/config mismatch")
    if f["development_metrics_sha256"]!=hashfile(out/"development/metrics.csv") or f["development_receipt_sha256"]!=hashfile(out/"development/completion.json") or f["legacy_selector_sha256"]!=hashfile(out/"selector.json"):
        raise ValueError("development artifacts changed")
    hold=[t for t in manifest if t["split"]=="holdout"]
    if set(f["choices"])!={t["task_id"] for t in hold}: raise ValueError("choice set mismatch")
    for t in hold:
        x=features(t,cfg); c=f["choices"][t["task_id"]]
        if not np.array_equal(x,c["features"]) or cfg["recipes"][predict(f["model"],x)]!=c["recipe"]:
            raise ValueError("choice not reproduced")
    return cfg,q,f,hold

def evaluate(out):
    cfg,q,f,hold=verified(out)
    if (out/"summary_v002.json").exists(): raise FileExistsError("do not overwrite summary")
    test,status=matrix(out/"holdout/metrics.csv",hold,cfg,"test_nmse")
    val,_=matrix(out/"holdout/metrics.csv",hold,cfg,"validation_nmse")
    receipt=load(out/"holdout/completion.json")
    if receipt["fits"]!=test.size or receipt["manifest_sha256"]!=f["manifest_sha256"] or receipt["config_sha256"]!=digest(cfg) or receipt["selector_sha256"]!=digest(load(out/"selector.json")) or receipt["implementation"]!=implementation_identity():
        raise ValueError("holdout receipt mismatch")
    recipes=cfg["recipes"]; fixed=f["model"]["base"]; median=np.median(test,axis=2); families=[t["family"] for t in hold]
    selected=np.array([recipes.index(f["choices"][t["task_id"]]["recipe"]) for t in hold])
    old=load(out/"holdout/choices.json"); knn=np.array([recipes.index(old[t["task_id"]]["feature_selected"]) for t in hold])
    ii=np.arange(len(hold)); jj=np.arange(test.shape[2])
    methods={"selected":median[ii,selected],"fixed":median[:,fixed],"legacy_knn":median[ii,knn],
             "validation_search":np.median(test[ii[:,None],np.argmin(val,axis=1),jj[None,:]],axis=1)}
    # Equal count of stored scalar values: fixed 97 knot values vs 97 network parameters.
    ref=[]; ref_full=[]
    for t in hold:
        d=task_data(t,cfg)
        knots=np.linspace(d["train_x"][0],d["train_x"][-1],q["reference_knots"])
        ky=np.interp(knots,d["train_x"],d["train_y"])
        ref.append(np.mean((np.interp(d["test_x"],knots,ky)-d["test_y"])**2))
        ref_full.append(np.mean((np.interp(d["test_x"],d["train_x"],d["train_y"])-d["test_y"])**2))
    methods.update(interpolation_97=np.array(ref),interpolation_128=np.array(ref_full))
    primary=comparison(methods["selected"],methods["fixed"],families,cfg,q,True)
    exploratory={a+"_vs_"+b:comparison(methods[a],methods[b],families,cfg,q) for a,b in (
        ("legacy_knn","fixed"),("validation_search","fixed"),("selected","validation_search"),("selected","interpolation_97"),("selected","interpolation_128"))}
    s={"experiment_id":"pilot-v002","primary":primary,"exploratory":exploratory,
       "selected_spec":f["model"]["spec"],"cv_chosen":f["cv_results"][f["chosen_index"]],
       "fixed_recipe":recipes[fixed],"choice_counts":dict(Counter(recipes[i] for i in selected)),
       "methods":{k:{"median_nmse":float(np.median(v)),"q25_q75":[float(i) for i in np.percentile(v,[25,75])]} for k,v in methods.items()},
       "data":{"development_fits":load(out/"development/completion.json")["fits"],"holdout_fits":test.size,
               "holdout_status":dict(status),"functions":len(hold),"seeds":cfg["initialization_seeds"]},
       "hashes":{"frozen_v002":hashfile(out/"frozen_v002.json"),"metrics":hashfile(out/"holdout/metrics.csv")},
       "cost":{"selected_fits_per_task_seed":1,"fixed_fits_per_task_seed":1,"validation_search_fits_per_task_seed":len(recipes),
               "development_seconds":load(out/"development/completion.json")["total_seconds"],"holdout_seconds":receipt["total_seconds"]}}
    with (out/"per_function_v002.csv").open("x",newline="") as h:
        w=csv.writer(h);w.writerow(["task_id","family","selected_recipe",*methods])
        for i,t in enumerate(hold):w.writerow([t["task_id"],t["family"],recipes[selected[i]],*[float(v[i]) for v in methods.values()]])
    save_json(out/"summary_v002.json",s)
    print(json.dumps(s,indent=2))

def factorial(out):
    cfg,q,f,hold=verified(out)
    if not (out/"summary_v002.json").exists(): raise ValueError("complete primary first")
    if (out/"factorial_v002.csv").exists(): raise FileExistsError("do not overwrite")
    seeds=cfg["initialization_seeds"]; arms=["sin_low","sin_high","tanh_low","tanh_high","spectral_observed","spectral_donor"]
    base_names=["sine_low","sine_high","sine_low","sine_high","sine_spectral","sine_spectral"]
    rows=[]; by_task=[]; start=time.perf_counter()
    for i,t in enumerate(hold):
        d=task_data(t,cfg); _,spectrum=describe_training(d["train_x"],d["train_y"])
        donor=hold[(i+q["factorial_donor_shift"])%len(hold)]
        dd=task_data(donor,cfg); _,sp_donor=describe_training(dd["train_x"],dd["train_y"])
        names=[r for r in base_names for _ in seeds]
        params,codes=initialize(names,seeds*len(arms),cfg["width"],d["train_x"],spectrum)
        n=len(seeds); codes[2*n:4*n]=TANH
        dp,dc=initialize(["sine_spectral"]*n,seeds,cfg["width"],d["train_x"],sp_donor)
        # Only w changes in spectral donor control. Other parameter draws remain identical.
        params["w"][5*n:6*n]=dp["w"]
        for key in ("b","c","d"):
            if not np.array_equal(params[key][4*n:5*n],params[key][5*n:6*n]):raise AssertionError("unmatched spectral control")
        for a,b in ((0,2),(1,3)):
            if any(not np.array_equal(params[k][a*n:(a+1)*n],params[k][b*n:(b+1)*n]) for k in params): raise AssertionError("activation pair mismatch")
        result,stat,secs,fail=fit_task(params,codes,d,cfg)
        pred=forward(result.final_params,codes,d["test_x"])
        err=np.mean((pred-d["test_y"])**2,axis=1)
        for j,v in enumerate(err):
            status=stat[j]
            if status!="ok" or not np.isfinite(v):v=cfg["divergence_penalty"]; status="diverged"
            rows.append([t["task_id"],t["family"],donor["task_id"],arms[j//n],seeds[j%n],float(v),status,secs])
            err[j]=v
        by_task.append(np.median(err.reshape(len(arms),n),axis=1))
        print(f"factorial {i+1}/{len(hold)}",flush=True)
    a=np.asarray(by_task); fam=[t["family"] for t in hold]
    contrasts={}
    for i,j in ((1,0),(3,2),(0,2),(1,3),(4,5)):
        contrasts[arms[i]+"_vs_"+arms[j]]=comparison(a[:,i],a[:,j],fam,cfg,q)
    with (out/"factorial_v002.csv").open("x",newline="") as h:
        w=csv.writer(h);w.writerow(["task_id","family","donor_id","arm","seed","test_nmse","status","batch_training_seconds"]);w.writerows(rows)
    s={"contrasts":contrasts,"fits":len(rows),"failed":sum(r[6]!="ok" for r in rows),"wall_seconds":time.perf_counter()-start,
       "environment":environment(),"arm_median_nmse":dict(zip(arms,map(float,np.median(a,axis=0))))}
    save_json(out/"factorial_summary_v002.json",s)
    print(json.dumps({k:v for k,v in s.items() if k!="environment"},indent=2))

def timing(out):
    cfg,q,f,_=verified(out)
    if (out/"timing_v002.csv").exists(): raise FileExistsError("do not overwrite")
    tasks=[next(t for t in make_manifest(cfg) if t["split"]=="development" and t["family"]==family) for family in cfg["families"]]
    seed=cfg["initialization_seeds"][0]; rows=[]
    def one(name,d,sp):
        params,codes=initialize([name],[seed],cfg["width"],d["train_x"],sp)
        result,status,_,_=fit_task(params,codes,d,cfg)
        val=float(np.mean((forward(result.final_params,codes,d["validation_x"])[0]-d["validation_y"])**2))
        return val if status[0]=="ok" and np.isfinite(val) else cfg["divergence_penalty"]
    rng=np.random.default_rng(777)
    for t in tasks:
        d=task_data(t,cfg)
        # Warm up one fit; excluded. Compare serial candidate fitting, no batch amortization.
        _,sp=describe_training(d["train_x"],d["train_y"])
        one(cfg["recipes"][f["model"]["base"]],d,sp)
        for rep in range(q["timing_repeats"]):
            for method in rng.permutation(["selected","fixed","validation_search"]):
                start=time.perf_counter()
                x,sp=describe_training(d["train_x"],d["train_y"])
                if method=="selected": names=[cfg["recipes"][predict(f["model"],x)]]
                elif method=="fixed": names=[cfg["recipes"][f["model"]["base"]]]
                else: names=cfg["recipes"]
                vals=[one(name,d,sp) for name in names]
                elapsed=time.perf_counter()-start
                rows.append([t["task_id"],rep,method,len(names),elapsed,names[int(np.argmin(vals))]])
    with (out/"timing_v002.csv").open("x",newline="") as h:
        w=csv.writer(h);w.writerow(["task_id","repeat","method","fits","seconds","chosen"]);w.writerows(rows)
    summary={method:{"median_seconds":float(np.median([r[4] for r in rows if r[2]==method])),
                     "range_seconds":[float(v) for v in (min(r[4] for r in rows if r[2]==method),max(r[4] for r in rows if r[2]==method))],
                     "n":sum(r[2]==method for r in rows)} for method in ["selected","fixed","validation_search"]}
    save_json(out/"timing_summary_v002.json",{"measurements":summary,"environment":environment(),"note":"serial fits, 5 development tasks, 3 repeats each, one seed, randomized method order; excludes development cost and task generation"})
    print(json.dumps(summary,indent=2))

def main():
    parser=argparse.ArgumentParser()
    parser.add_argument("phase",choices=["freeze","evaluate","factorial","timing"])
    parser.add_argument("--out",required=True,type=Path)
    args=parser.parse_args()
    {"freeze":freeze,"evaluate":evaluate,"factorial":factorial,"timing":timing}[args.phase](args.out)

if __name__=="__main__": main()
