"""Graph-motif library and budgeted constructive regression (no learned discovery claim)."""
from __future__ import annotations
import argparse, csv, hashlib, json, math, time
from collections import Counter
from pathlib import Path
import numpy as np
from .benchmark import digest, save_json, environment
from .tasks import evaluate_function

ROOT=Path(__file__).resolve().parents[2]
CONFIG=ROOT/"configs/motif_v001.json"
BASE_FAMILIES=("sin","relu","gaussian","tanh")
COMPOSITE=("tent","windowed","phase_modulated")

def node(op, edges, b=0.):
    return {"op":op,"edges":[[int(i),float(w)] for i,w in edges],"b":float(b)}

def motif(kind,params,nodes,out):
    # Node 0 = input x. Output is a weighted sum with no private bias.
    # Count all affine edge and bias slots, including fixed coefficients;
    # output connections count separately. No sharing across motif instances.
    return {"kind":kind,"params":[float(x) for x in params],"nodes":nodes,
            "out":[[int(i),float(c)] for i,c in out],
            "slots":sum(len(n["edges"])+1 for n in nodes)+len(out)}

def unary(kind,a,b):
    return motif(kind,[a,b],[node(kind,[(0,a)],b)],[(1,1.)])

def tent(c,h):
    return motif("tent",[c,h],[node("relu",[(0,1.)],-c+h),
            node("relu",[(0,1.)],-c),node("relu",[(0,1.)],-c-h)],
            [(1,1./h),(2,-2./h),(3,1./h)])

def windowed(c,h,w,p):
    return motif("windowed",[c,h,w,p],
        [node("gaussian",[(0,1./h)],-c/h),node("sin",[(0,w)],p),
         node("square",[(1,1.),(2,1.)]),node("square",[(1,1.),(2,-1.)])],
        [(3,.25),(4,-.25)])

def phase_mod(w,v,a,p):
    return motif("phase_modulated",[w,v,a,p],
                 [node("sin",[(0,v)]),node("sin",[(0,w),(1,a)],p)],[(2,1.)])

def graph(g,x):
    vals=[np.asarray(x,dtype=float)]
    for n in g["nodes"]:
        z=np.zeros_like(vals[0])+n["b"]
        for i,w in n["edges"]: z+=w*vals[i]
        op=n["op"]
        if op=="sin": y=np.sin(z)
        elif op=="relu": y=np.maximum(0.,z)
        elif op=="gaussian": y=np.exp(-.5*z*z)
        elif op=="tanh": y=np.tanh(z)
        elif op=="square": y=z*z
        else: raise ValueError(op)
        vals.append(y)
    return sum(c*vals[i] for i,c in g["out"])

def library():
    pi=np.pi
    base=[]
    for w in np.arange(.5,12.01,.5)*pi:
        for p in (0.,pi/2):base.append(unary("sin",w,p))
    for c in np.linspace(-.9,.9,19):base.append(unary("relu",1.,-c))
    for c in np.linspace(-.9,.9,13):
        for h in (.08,.16,.32):base.append(unary("gaussian",1./h,-c/h))
    for c in np.linspace(-.9,.9,13):
        for a in (2.,8.,16.):base.append(unary("tanh",a,-a*c))
    extra=[]
    for c in np.linspace(-.75,.75,7):
        for h in (.125,.25,.5):extra.append(tent(c,h))
    for c in np.linspace(-.75,.75,5):
        for h in (.15,.3,.6):
            for w in np.array([1,2,3,4,6,8,10,12])*pi:
                for p in (0.,pi/2):extra.append(windowed(c,h,w,p))
    for w in np.array([1,2,3,4,6,8,10,12])*pi:
        for v in np.array([.5,1.,2.,3.])*pi:
            for a in (.5,1.5):
                for p in (0.,pi/2):extra.append(phase_mod(w,v,a,p))
    # Deterministic dense unary control with exactly the same candidate count.
    # Round-robin kinds, continuous off-grid parameters. Fixed seed, no target observations.
    rng=np.random.default_rng(90210); dense=list(base)
    for i in range(len(extra)):
        k=BASE_FAMILIES[i%4]
        if k=="sin":g=unary(k,rng.uniform(.5,12)*pi,rng.uniform(-pi,pi))
        elif k=="relu":g=unary(k,1.,-rng.uniform(-.9,.9))
        elif k=="gaussian":
            a=1/rng.uniform(.06,.5);g=unary(k,a,-a*rng.uniform(-.9,.9))
        else:
            a=rng.uniform(1.,20.);g=unary(k,a,-a*rng.uniform(-.9,.9))
        dense.append(g)
    return base,base+extra,dense

def manifest(cfg):
    out=[]
    for fi,f in enumerate(cfg["families"]):
        for i in range(cfg["tasks_per_family"]):
            identity=[cfg["task_seed"],fi,i]
            r=np.random.default_rng(np.random.SeedSequence(identity))
            p={"polynomial":r.normal(size=5).tolist(),"frequencies":r.uniform(.5,12,3).tolist(),
               "phases":r.uniform(-np.pi,np.pi,3).tolist(),"amplitudes":r.uniform(.3,1.,3).tolist(),
               "centers":r.uniform(-.75,.75,3).tolist(),"widths":r.uniform(.05,.35,3).tolist(),
               "knots":r.uniform(-.75,.75,3).tolist(),"kink_weights":r.normal(size=3).tolist(),
               "carrier":float(r.uniform(2.,10.)*np.pi),"modulator":float(r.uniform(.5,3.)*np.pi),
               "depth":float(r.uniform(.3,2.)),"phase":float(r.uniform(-np.pi,np.pi)),
               "center":float(r.uniform(-.65,.65)),"width":float(r.uniform(.12,.45))}
            out.append({"id":f"{f}-{i:02d}","identity":identity,"family":f,"parameters":p})
    return out

def target(t,x):
    p=t["parameters"]; f=t["family"]
    if f not in ("windowed","phase_modulated","windowed_phase"):return evaluate_function(t,x)
    wave=np.sin(p["carrier"]*x+p["phase"])
    mod=np.sin(p["carrier"]*x+p["depth"]*np.sin(p["modulator"]*x)+p["phase"])
    envelope=np.exp(-.5*((x-p["center"])/p["width"])**2)
    # Off-grid parameters; all tasks have a small independent affine term.
    baseline=.15*p["polynomial"][0]+.1*p["polynomial"][1]*x
    return baseline+{"windowed":envelope*wave,"phase_modulated":mod,"windowed_phase":envelope*mod}[f]

def observations(t,cfg,include_test=False):
    n=cfg["n_train"]; x=-1+2*(np.arange(n)+.5)/n
    rng=np.random.default_rng(np.random.SeedSequence(t["identity"]+[991]))
    xv=np.sort(rng.uniform(-1.,1.,cfg["n_validation"]))
    y=target(t,x); mu=float(y.mean()); sd=max(float(y.std()),1e-12)
    d={"x":x,"y":(y-mu)/sd,"xv":xv,"yv":(target(t,xv)-mu)/sd}
    if include_test:
        xt=-1+2*(np.arange(cfg["n_test"])+.5)/cfg["n_test"]
        assert not np.intersect1d(x,xt).size
        d.update(xt=xt,yt=(target(t,xt)-mu)/sd)
    return d

def design(lib,x):
    return np.column_stack([graph(g,x) for g in lib])

def predict_record(record,lib,x):
    out=record["intercept"]+record["linear"]*x
    for i,c in zip(record["ids"],record["coefficients"]):out=out+c*graph(lib[i],x)
    return out

def select(lib,d,cfg):
    # Affine skip is always present: two scalar slots.
    # Residualized, normalized training columns prevent a raw amplitude advantage.
    x,y,xv,yv=d["x"],d["y"],d["xv"],d["yv"]
    a=np.column_stack([np.ones(len(x)),x]); av=np.column_stack([np.ones(len(xv)),xv])
    X=design(lib,x); V=design(lib,xv); c0=np.linalg.lstsq(a,X,rcond=None)[0]
    Z=X-a@c0; ZV=V-av@c0; norms=np.linalg.norm(Z,axis=0)
    good=norms>1e-10; norms=np.where(good,norms,1.); Z/=norms; ZV/=norms
    init=np.linalg.lstsq(a,y,rcond=None)[0]; res=y-a@init
    best={"ids":[],"coefficients":[],"intercept":float(init[0]),"linear":float(init[1]),
          "slots":2,"validation_nmse":float(np.mean((av@init-yv)**2))}
    chosen=[]; slots=2; costs=np.array([g["slots"] for g in lib]); steps=0
    while True:
        available=good & (costs<=cfg["slot_budget"]-slots)
        if not np.any(available):break
        score=np.abs(Z.T@res)/np.sqrt(costs)
        score[~available]=-np.inf
        j=int(np.argmax(score))
        if score[j]<1e-12:break
        chosen.append(j);good[j]=False;slots+=int(costs[j]);steps+=1
        zs=Z[:,chosen]
        co=np.linalg.solve(zs.T@zs+cfg["ridge"]*np.eye(len(chosen)),zs.T@(y-a@init))
        res=y-a@init-zs@co
        vp=av@init+ZV[:,chosen]@co
        ve=float(np.mean((vp-yv)**2))
        if ve<best["validation_nmse"]:
            raw=co/norms[chosen]; linear=init-c0[:,chosen]@raw
            best={"ids":chosen.copy(),"coefficients":raw.tolist(),"intercept":float(linear[0]),"linear":float(linear[1]),
                  "slots":slots,"validation_nmse":ve}
    best["search_steps"]=steps
    check=float(np.mean((predict_record(best,lib,xv)-yv)**2))
    if not np.isclose(check,best["validation_nmse"],rtol=1e-7,atol=1e-12):raise AssertionError("expanded graph prediction mismatch")
    return best

def source():
    return {"code":hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
            "config":hashlib.sha256(CONFIG.read_bytes()).hexdigest(),
            "tasks":hashlib.sha256((ROOT/"src/fbi/tasks.py").read_bytes()).hexdigest()}

def libraries():
    a,b,c=library()
    return {**{k:[g for g in a if g["kind"]==k] for k in BASE_FAMILIES},
            "heterogeneous":a,"graph":b,"dense_unary":c}

def compact(path,value):
    path.write_text(json.dumps(value,ensure_ascii=False,separators=(",",":"),allow_nan=False)+"\n")

def freeze(out):
    if out.exists():raise FileExistsError(out)
    out.mkdir(parents=True); cfg=json.loads(CONFIG.read_text()); tasks=manifest(cfg); libs=libraries()
    save_json(out/"config.json",cfg);compact(out/"manifest.json",tasks);compact(out/"library.json",libs)
    save_json(out/"environment.json",environment())
    start=time.perf_counter();records=[]
    for i,t in enumerate(tasks):
        d=observations(t,cfg); fits={}
        for k,lib in libs.items():
            s=time.perf_counter();fit=select(lib,d,cfg);fit["seconds"]=time.perf_counter()-s;fits[k]=fit
        pure=min(BASE_FAMILIES,key=lambda k:fits[k]["validation_nmse"])
        records.append({"id":t["id"],"pure_choice":pure,"fits":fits})
        print(f"fit {i+1}/{len(tasks)} {t['id']}",flush=True)
    compact(out/"frozen.json",{"source":source(),"config_digest":digest(cfg),"manifest_digest":digest(tasks),"library_digest":digest(libs),"records":records,
                                "fit_wall_seconds":time.perf_counter()-start})
    print("frozen",len(records),"models",len(records)*len(libs),"dictionary counts",{k:len(v) for k,v in libs.items()})

def contrast(rows,a,b,groups,cfg):
    rs=[r for r in rows if r["family"] in groups]
    delta=np.array([np.log((r[a]+1e-12)/(r[b]+1e-12)) for r in rs])
    fam=np.array([r["family"] for r in rs]); ds=[delta[fam==g] for g in groups]
    point=float(-np.expm1(np.mean([g.mean() for g in ds])))
    rng=np.random.default_rng(cfg["bootstrap_seed"])
    v=np.mean([g[rng.integers(len(g),size=(cfg["bootstrap_replicates"],len(g)))].mean(1) for g in ds],axis=0)
    lo,hi=map(float,np.percentile(-np.expm1(v),[2.5,97.5]))
    return {"improvement":point,"ci95":[lo,hi],"wins":int((delta< -1e-12).sum()),"ties":int((abs(delta)<=1e-12).sum()),"losses":int((delta>1e-12).sum())}

def evaluate(out):
    if (out/"summary.json").exists():raise FileExistsError("already evaluated")
    cfg=json.loads(CONFIG.read_text());tasks=manifest(cfg);libs=libraries();fr=json.loads((out/"frozen.json").read_text())
    if digest(json.loads((out/"config.json").read_text()))!=digest(cfg) or digest(json.loads((out/"manifest.json").read_text()))!=digest(tasks) or digest(json.loads((out/"library.json").read_text()))!=digest(libs):raise ValueError("saved config, manifest or library mismatch")
    if fr["source"]!=source() or fr["config_digest"]!=digest(cfg) or fr["manifest_digest"]!=digest(tasks) or fr["library_digest"]!=digest(libs):raise ValueError("freeze mismatch")
    if [r["id"] for r in fr["records"]]!=[t["id"] for t in tasks]:raise ValueError("task mismatch")
    rows=[]; counts=Counter(); family_counts={}
    for t,r in zip(tasks,fr["records"]):
        d=observations(t,cfg,True); row={"id":t["id"],"family":t["family"]}
        for k,fit in r["fits"].items():
            p=predict_record(fit,libs[k],d["xt"]); err=float(np.mean((p-d["yt"])**2))
            if fit["slots"]>cfg["slot_budget"] or not np.isfinite(err):raise ValueError("invalid fit")
            row[k]=err; row[k+"_slots"]=fit["slots"]
        row["best_pure"]=row[r["pure_choice"]]
        knots=np.linspace(d["x"][0],d["x"][-1],min(cfg["slot_budget"],len(d["x"])))
        row["interpolation"]=float(np.mean((np.interp(d["xt"],knots,np.interp(knots,d["x"],d["y"]))-d["yt"])**2))
        c=Counter(libs["graph"][i]["kind"] for i in r["fits"]["graph"]["ids"]);counts.update(c)
        family_counts.setdefault(t["family"],Counter()).update(c)
        rows.append(row)
    with (out/"metrics.csv").open("x",newline="") as h:
        w=csv.DictWriter(h,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
    primary=contrast(rows,"graph","dense_unary",cfg["primary_families"],cfg)
    lo,hi=primary["ci95"]; threshold=cfg["practical_improvement"]
    primary["decision"]="PASS" if lo>threshold else "FAIL" if hi<threshold else "UNCERTAIN"
    methods=["best_pure","heterogeneous","dense_unary","graph","interpolation"]
    summary={"experiment_id":cfg["experiment_id"],"primary":primary,"n_functions":len(rows),"n_primary":sum(r["family"] in cfg["primary_families"] for r in rows),
             "dictionary_counts":{k:len(v) for k,v in libs.items()},"fits":len(rows)*len(libs),"graph_motif_counts":dict(counts),
             "family_motif_counts":{k:dict(v) for k,v in family_counts.items()},
             "median_nmse":{k:float(np.median([r[k] for r in rows])) for k in methods},
             "family_medians":{g:{k:float(np.median([r[k] for r in rows if r["family"]==g])) for k in methods} for g in cfg["families"]},
             "family_graph_vs_dense":{g:contrast(rows,"graph","dense_unary",[g],cfg) for g in cfg["families"]},
             "exploratory":{k:contrast(rows,"graph",k,cfg["primary_families"],cfg) for k in ("heterogeneous","best_pure","interpolation")},
             "timing_medians":{k:float(np.median([r["fits"][k]["seconds"] for r in fr["records"]])) for k in libs},
             "fit_wall_seconds":fr["fit_wall_seconds"],"freeze_sha256":hashlib.sha256((out/"frozen.json").read_bytes()).hexdigest()}
    save_json(out/"summary.json",summary);print(json.dumps(summary,indent=2))

def main():
    p=argparse.ArgumentParser();p.add_argument("phase",choices=("freeze","evaluate"));p.add_argument("--out",type=Path,required=True);a=p.parse_args()
    {"freeze":freeze,"evaluate":evaluate}[a.phase](a.out)
if __name__=="__main__":main()
