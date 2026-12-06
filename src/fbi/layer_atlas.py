"""Controlled multi-layer activation order and topology atlas, NumPy float64."""
from __future__ import annotations
import argparse,csv,hashlib,itertools,json,math,time
from pathlib import Path
import numpy as np
from .benchmark import save_json,environment,digest
ROOT=Path(__file__).resolve().parents[2]
CONFIG=ROOT/"configs/layer_v001.json"
ACT=("relu","sin","tanh","gaussian")
TOPO=("block","cross")
FAMILIES=("additive_kink","additive_smooth","relu_then_sin","sin_then_relu","third_tanh")
R=lambda z:np.maximum(z,0)

def arms():
    out=[]
    for d in (2,3):
        pairs=itertools.product(ACT if d==2 else ACT[:2],repeat=2)
        for pair in pairs:
            for last in (("",) if d==2 else ACT):
                seq=pair if d==2 else (*pair,last)
                for topo in itertools.product(TOPO,repeat=d-1):
                    out.append({"id":f"d{d}:"+"-".join(seq)+":"+"-".join(topo),"sequence":list(seq),"topology":list(topo),"width":8,"budget":65 if d==2 else 105})
    for budget,width in ((65,16),(105,26)):
        for a in ACT:
            out.append({"id":f"shallow{budget}:{a}","sequence":[a],"topology":[],"width":width,"budget":budget})
    return out

def mask_for(kind,m=8):
    if kind=="block":
        return np.array([[int(i//(m//2)==j//(m//2)) for j in range(m)] for i in range(m)],dtype=float)
    if kind=="cross":
        # Every output sees 2 inputs per group, and each input has degree 4.
        return np.array([[int((i%(m//2)-j%(m//2))%(m//2) in (0,1)) for j in range(m)] for i in range(m)],dtype=float)
    raise ValueError(kind)

def masks(arm):
    d=len(arm["sequence"]); m=arm["width"]
    first=np.ones((2,m)) if d==1 else np.array([[int(j//4==i) for j in range(m)] for i in range(2)],dtype=float)
    return [first,*[mask_for(k,m) for k in arm["topology"]],np.ones((m,1))]

def param_count(ms):
    return int(sum(m.sum()+m.shape[1] for m in ms))

def manifest(cfg):
    out=[]
    for fi,f in enumerate(cfg["families"]):
        for i in range(cfg["tasks_per_family"]):
            identity=[cfg["task_seed"],fi,i]
            rng=np.random.default_rng(np.random.SeedSequence(identity))
            p={"a":rng.uniform(.7,1.3,4).tolist(),"k":rng.uniform(-.6,.6,4).tolist(),
               "w":rng.uniform(2.,5.,4).tolist(),"p":rng.uniform(-1.,1.,4).tolist(),
               "mix":float(rng.uniform(.7,1.3)),"b":float(rng.uniform(-.35,.35))}
            out.append({"id":f"{f}-{i:02d}","family":f,"identity":identity,"params":p})
    return out

def target(t,x):
    a,k,w,p=(np.array(t["params"][key]) for key in ("a","k","w","p"))
    z,b=t["params"]["mix"],t["params"]["b"]; u,v=x.T
    r1=a[0]*R(w[0]*(u-k[0]))-a[1]*R(w[1]*(k[1]-u))
    r2=a[2]*R(w[2]*(v-k[2]))-a[3]*R(w[3]*(k[3]-v))
    s1=a[0]*np.sin(w[0]*u+p[0])+a[1]*np.sin(w[1]*u+p[1])
    s2=a[2]*np.sin(w[2]*v+p[2])+a[3]*np.sin(w[3]*v+p[3])
    if t["family"]=="additive_kink":return r1+r2
    if t["family"]=="additive_smooth":return a[0]*np.exp(-.5*(w[0]*(u-k[0]))**2)+a[2]*np.tanh(w[2]*(v-k[2]))
    if t["family"]=="relu_then_sin":return np.sin(z*r1+r2+b)
    if t["family"]=="sin_then_relu":return R(z*s1+s2+b)
    if t["family"]=="third_tanh":return np.tanh(a[0]*np.sin(z*r1+r2+b)+a[2]*np.sin(r1-z*r2+p[0]))
    raise ValueError(t["family"])

def data(t,cfg,test=False):
    # Independent RNG substreams; test labels are not constructed in fitting.
    d={}
    for split,offset in (("train",101),("validation",102),("test",103)):
        if split=="test" and not test:continue
        rng=np.random.default_rng(np.random.SeedSequence(t["identity"]+[offset]))
        x=rng.uniform(-1,1,(cfg["n_"+split],2))
        d[split+"_x"]=x;d[split+"_y"]=target(t,x)
    y=d["train_y"];mu=float(y.mean());sd=max(float(y.std()),1e-12)
    for key in d:
        if key.endswith("_y"):d[key]=(d[key]-mu)/sd
    return d

def activation(z,codes):
    y=np.empty_like(z); dy=np.empty_like(z)
    for i,name in enumerate(ACT):
        mask=codes==i
        if not np.any(mask):continue
        v=z[mask]
        if name=="relu":a=R(v);b=(v>0).astype(float)
        elif name=="sin":a=np.sin(v);b=np.cos(v)
        elif name=="tanh":a=np.tanh(v);b=1-a*a
        else:a=np.exp(-.5*v*v);b=-v*a
        y[mask]=a;dy[mask]=b
    return y,dy

def init_batch(specs,cfg):
    # Same base draws across order/topology at fixed depth/width/seed.
    # Separate layer streams, identical scaling at fixed fan-in.
    masks_by=[masks(a) for a,seed in specs]
    shape=[m.shape for m in masks_by[0]]
    M=[np.stack([m[i] for m in masks_by]) for i in range(len(shape))]
    W=[];B=[]
    for l,(n,m) in enumerate(shape):
        ws=[];bs=[]
        for k,(a,seed) in enumerate(specs):
            rng=np.random.default_rng(np.random.SeedSequence([seed,l,n,m]))
            w=rng.standard_normal((n,m));b=rng.normal(0,.5,m)
            if l==len(shape)-1:b[:]=0.
            scale=cfg["initial_scale"] if l<len(shape)-1 else 1.
            ws.append(w*M[l][k]*scale/np.sqrt(M[l][k].sum(axis=0)))
            bs.append(b)
        W.append(np.stack(ws));B.append(np.stack(bs))
    codes=[np.array([ACT.index(a["sequence"][l]) for a,seed in specs]) for l in range(len(shape)-1)]
    return W,B,M,codes

def forward(W,B,codes,x):
    h=np.broadcast_to(x,(len(W[0]),*x.shape))
    hs=[h]; ds=[]
    for w,b,c in zip(W[:-1],B[:-1],codes):
        h,d=activation(h@w+b[:,None,:],c);hs.append(h);ds.append(d)
    y=(h@W[-1]+B[-1][:,None,:])[:,:,0]
    return y,hs,ds

def loss_grad(W,B,M,codes,x,y):
    pred,hs,ds=forward(W,B,codes,x)
    e=pred-y[None,:];loss=np.mean(e*e,axis=1)
    d=(2./x.shape[0])*e[:,:,None]
    gw=[None]*len(W);gb=[None]*len(B)
    for l in reversed(range(len(W))):
        gw[l]=(hs[l].transpose(0,2,1)@d)*M[l];gb[l]=d.sum(axis=1)
        if l:d=(d@W[l].transpose(0,2,1))*ds[l-1]
    return loss,gw,gb

def descriptor(W,B,codes,x):
    _,hs,ds=forward(W,B,codes,x)
    out=[]
    for h,d in zip(hs[1:],ds):
        q=h-h.mean(1,keepdims=True);cov=q.transpose(0,2,1)@q/h.shape[1]
        tr=np.trace(cov,axis1=1,axis2=2)
        rank=tr*tr/np.maximum(np.sum(cov*cov,axis=(1,2)),1e-30)
        out.append(np.stack([np.sqrt(np.mean(h*h,axis=(1,2))),rank,np.mean(abs(d)<1e-3,axis=(1,2))],axis=1))
    return np.stack(out,axis=1)

def fit_batch(specs,cfg,d):
    W,B,M,codes=init_batch(specs,cfg);before=descriptor(W,B,codes,d["train_x"])
    initial=[p.copy() for p in W+B];P=W+B;mom=[np.zeros_like(p) for p in P];var=[np.zeros_like(p) for p in P]
    for step in range(1,cfg["steps"]+1):
        loss,gw,gb=loss_grad(W,B,M,codes,d["train_x"],d["train_y"])
        for i,(p,g) in enumerate(zip(P,gw+gb)):
            mom[i]*=.9;mom[i]+=.1*g;var[i]*=.999;var[i]+=.001*g*g
            p-=cfg["lr"]*(mom[i]/(1-.9**step))/(np.sqrt(var[i]/(1-.999**step))+1e-8)
    after=descriptor(W,B,codes,d["train_x"])
    vp=forward(W,B,codes,d["validation_x"])[0]
    err=np.mean((vp-d["validation_y"])**2,axis=1)
    if not all(np.all(np.isfinite(x)) for x in [*P,err,before,after]):raise FloatingPointError("nonfinite batch; preserve run as failed; no retry or selective deletion")
    for w,m in zip(W,M):
        if np.any(w[m==0]!=0):raise AssertionError("masked connection moved")
    return W,B,initial,before,after,err

def source():
    return {p.name:hashlib.sha256(p.read_bytes()).hexdigest() for p in (Path(__file__),CONFIG)}

def freeze(out):
    if out.exists():raise FileExistsError(out)
    out.mkdir(parents=True);(out/"arrays").mkdir()
    cfg=json.loads(CONFIG.read_text());ts=manifest(cfg);aa=arms()
    save_json(out/"config.json",cfg);save_json(out/"manifest.json",ts);save_json(out/"arms.json",aa);save_json(out/"environment.json",environment())
    groups={}
    for a in aa:
        if param_count(masks(a))!=a["budget"]:raise AssertionError(a)
        groups.setdefault((len(a["sequence"]),a["width"]),[]).extend((a,s) for s in cfg["seeds"])
    all_rows=[];started=time.perf_counter();hashes={}
    for i,t in enumerate(ts):
        d=data(t,cfg)
        for (depth,width),specs in groups.items():
            start=time.perf_counter()
            try: W,B,I,pre,post,val=fit_batch(specs,cfg,d)
            except FloatingPointError as exc:
                save_json(out/"failure.json",{"task":t["id"],"depth":depth,"width":width,"reason":str(exc),"arms":[[a["id"],s] for a,s in specs]})
                raise
            sec=time.perf_counter()-start
            arrays={"arm_ids":np.array([a["id"] for a,s in specs]),"seeds":np.array([s for a,s in specs]),"validation_nmse":val,"initial_descriptor":pre,"final_descriptor":post}
            for l,(w,b) in enumerate(zip(W,B)):
                arrays[f"W{l}"]=w;arrays[f"B{l}"]=b;arrays[f"initial_W{l}"]=I[l];arrays[f"initial_B{l}"]=I[len(W)+l]
            file=out/"arrays"/f'{t["id"]}-d{depth}-w{width}.npz';np.savez_compressed(file,**arrays);hashes[file.name]=hashlib.sha256(file.read_bytes()).hexdigest()
            for j,(a,s) in enumerate(specs):
                all_rows.append({"task_id":t["id"],"family":t["family"],"arm_id":a["id"],"seed":s,"depth":depth,"budget":a["budget"],"validation_nmse":float(val[j]),"batch_seconds":sec,"batch_models":len(specs)})
        print(f"fit {i+1}/{len(ts)} {t['id']}",flush=True)
    with (out/"validation.csv").open("x",newline="") as h:
        w=csv.DictWriter(h,fieldnames=list(all_rows[0]));w.writeheader();w.writerows(all_rows)
    receipt={"source":source(),"config_digest":digest(cfg),"manifest_digest":digest(ts),"arms_digest":digest(aa),"array_sha256":hashes,"validation_sha256":hashlib.sha256((out/"validation.csv").read_bytes()).hexdigest(),"fits":len(all_rows),"wall_seconds":time.perf_counter()-started}
    save_json(out/"freeze.json",receipt);print(json.dumps({k:v for k,v in receipt.items() if k!="array_sha256"},indent=2))

def contrast(a,b,fam,groups,cfg):
    delta=np.log((np.array(a)+1e-12)/(np.array(b)+1e-12));fam=np.array(fam);ds=[delta[fam==g] for g in groups]
    mean=np.mean([g.mean() for g in ds]);point=float(-np.expm1(mean))
    rng=np.random.default_rng(cfg["bootstrap_seed"])
    draws=np.mean([g[rng.integers(len(g),size=(cfg["bootstrap_replicates"],len(g)))].mean(1) for g in ds],axis=0)
    lo,hi=map(float,np.percentile(-np.expm1(draws),[2.5,97.5]))
    return {"improvement":point,"ci95":[lo,hi],"wins":int((delta< -1e-12).sum()),"ties":int((abs(delta)<=1e-12).sum()),"losses":int((delta>1e-12).sum())}

def evaluate(out):
    cfg=json.loads(CONFIG.read_text());ts=manifest(cfg);aa=arms();aid={a["id"]:a for a in aa};receipt=json.loads((out/"freeze.json").read_text())
    if (out/"summary.json").exists():raise FileExistsError("already evaluated")
    if receipt["source"]!=source() or receipt["config_digest"]!=digest(cfg) or receipt["manifest_digest"]!=digest(ts) or receipt["arms_digest"]!=digest(aa) or receipt["validation_sha256"]!=hashlib.sha256((out/"validation.csv").read_bytes()).hexdigest():raise ValueError("freeze mismatch")
    if digest(json.loads((out/"config.json").read_text()))!=digest(cfg) or digest(json.loads((out/"manifest.json").read_text()))!=digest(ts) or digest(json.loads((out/"arms.json").read_text()))!=digest(aa):raise ValueError("stored config/manifest/arms mismatch")
    if set(receipt["array_sha256"])!={f.name for f in (out/"arrays").glob("*.npz")}:raise ValueError("array file set mismatch")
    rows=[]; desc=[]
    for t in ts:
        d=data(t,cfg,True)
        for f in sorted((out/"arrays").glob(t["id"]+"-*.npz")):
            if receipt["array_sha256"][f.name]!=hashlib.sha256(f.read_bytes()).hexdigest():raise ValueError("array mismatch")
            with np.load(f,allow_pickle=False) as z:
                ids=z["arm_ids"];seeds=z["seeds"];seq=[aid[x]["sequence"] for x in ids];dep=len(seq[0]);W=[z[f"W{l}"] for l in range(dep+1)];B=[z[f"B{l}"] for l in range(dep+1)]
                c=[np.array([ACT.index(s[l]) for s in seq]) for l in range(dep)]
                err=np.mean((forward(W,B,c,d["test_x"])[0]-d["test_y"])**2,axis=1)
                if not np.all(np.isfinite(err)):raise FloatingPointError("test")
                for j,(a,s) in enumerate(zip(ids,seeds)):
                    rows.append({"task_id":t["id"],"family":t["family"],"arm_id":str(a),"seed":int(s),"validation_nmse":float(z["validation_nmse"][j]),"test_nmse":float(err[j])})
                    for l in range(dep):
                        for stage in ("initial","final"):
                            rms,rank,sat=z[stage+"_descriptor"][j,l]
                            desc.append({"task_id":t["id"],"arm_id":str(a),"seed":int(s),"layer":l+1,"stage":stage,"rms":float(rms),"effective_rank":float(rank),"small_derivative_fraction":float(sat)})
    index={(r["task_id"],r["arm_id"],r["seed"]):r for r in rows}
    expected={(t["id"],a["id"],s) for t in ts for a in aa for s in cfg["seeds"]}
    if len(rows)!=len(index) or set(index)!=expected or len(rows)!=receipt["fits"]:raise ValueError("incomplete or duplicate")
    for name,records in (("metrics.csv",rows),("layer_descriptors.csv",desc)):
        with (out/name).open("x",newline="") as h:
            w=csv.DictWriter(h,fieldnames=list(records[0]));w.writeheader();w.writerows(records)
    def e(t,a,key="test_nmse"):
        return float(np.median([index[t["id"],a,s][key] for s in cfg["seeds"]]))
    matched=[];reversed_=[];families=[]
    for t in ts:
        if t["family"] not in ("relu_then_sin","sin_then_relu"):continue
        a,b=("relu","sin") if t["family"]=="relu_then_sin" else ("sin","relu")
        matched.append(e(t,f"d2:{a}-{b}:cross"));reversed_.append(e(t,f"d2:{b}-{a}:cross"));families.append(t["family"])
    primary=contrast(matched,reversed_,families,["relu_then_sin","sin_then_relu"],cfg)
    lo,hi=primary["ci95"];threshold=cfg["practical_improvement"]
    primary["decision"]="PASS" if lo>threshold else "FAIL" if hi<threshold else "UNCERTAIN"
    # Averaging log ratios across arms within each task first, then across tasks.
    atlas=[];family_summary={}; topology={}
    for family in cfg["families"]:
        tt=[t for t in ts if t["family"]==family];fs={}
        for a in aa:
            vals=[e(t,a["id"]) for t in tt]
            atlas.append({"family":family,"arm_id":a["id"],"depth":len(a["sequence"]),"budget":a["budget"],"median_nmse":float(np.median(vals)),"geomean_nmse":float(np.exp(np.mean(np.log(np.array(vals)+1e-12))))})
        for depth in (2,3):
            pool=[a for a in aa if len(a["sequence"])==depth]
            # Purely descriptive; select per task by validation, not test.
            winners=[min(pool,key=lambda a:e(t,a["id"],"validation_nmse"))["id"] for t in tt]
            shallow=[a for a in aa if len(a["sequence"])==1 and a["budget"]==pool[0]["budget"]]
            sw=[min(shallow,key=lambda a:e(t,a["id"],"validation_nmse"))["id"] for t in tt]
            v=[e(t,a) for t,a in zip(tt,winners)];b=[e(t,a) for t,a in zip(tt,sw)]
            fs[str(depth)]={"selected_deep_median":float(np.median(v)),"selected_shallow_median":float(np.median(b)),"deep_vs_shallow":contrast(v,b,[family]*len(tt),[family],cfg),"deep_choices":winners,"shallow_choices":sw}
            for layer in range(depth-1):
                pairs=[(a["id"],a["id"].rsplit(":",1)[0]+":"+"-".join("cross" if j==layer else k for j,k in enumerate(a["topology"]))) for a in pool if a["topology"][layer]=="block"]
                task_d=[np.mean([math.log((e(t,b)+1e-12)/(e(t,a)+1e-12)) for a,b in pairs]) for t in tt]
                topology[f"{family}:d{depth}:edge{layer+1}"]={"cross_vs_block_improvement":float(-np.expm1(np.mean(task_d))),"pairs_per_task":len(pairs)}
        family_summary[family]=fs
    with (out/"atlas.csv").open("x",newline="") as h:
        w=csv.DictWriter(h,fieldnames=list(atlas[0]));w.writeheader();w.writerows(atlas)
    summary={"experiment_id":cfg["experiment_id"],"primary":primary,"n_tasks":len(ts),"n_primary":len(matched),"fits":len(rows),"descriptor_rows":len(desc),"arms":len(aa),"family_summary":family_summary,"topology":topology,"fit_wall_seconds":receipt["wall_seconds"],"frozen_sha256":hashlib.sha256((out/"freeze.json").read_bytes()).hexdigest()}
    save_json(out/"summary.json",summary)
    print(json.dumps({k:v for k,v in summary.items() if k!="family_summary"},indent=2))

def main():
    p=argparse.ArgumentParser();p.add_argument("phase",choices=("freeze","evaluate"));p.add_argument("--out",type=Path,required=True);a=p.parse_args();{"freeze":freeze,"evaluate":evaluate}[a.phase](a.out)
if __name__=="__main__":main()
