import os
for k in ['OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','OMP_NUM_THREADS','BLIS_NUM_THREADS']:os.environ[k]='1'
import numpy as np, scipy, csv, json, time, platform, hashlib,itertools
from scipy.linalg import eigh
from scipy.special import eval_legendre
from scipy.stats import beta
from pathlib import Path
P=Path(__file__).resolve().parent;DIMS=[12,32,64,128];FAMS=['smooth','local','oscillatory','mixed'];N=768
ARMS=['fixed','coefficient','metric','stable_metric','stable_fixed','metric_ridge','stable_metric_ridge']
def raw(x):
 x=x[...,None];return np.concatenate([np.tanh(2*(x-np.array([-.75,-.25,.25,.75]))),np.exp(-5*(x-np.array([-1,-.6,-.2,.2,.6,1]))**2)],-1)
def grid(a,b,n):return a+(np.arange(n)+.5)*(b-a)/n
G=grid(-1,1,4096);O=np.r_[grid(-2,-1,4096),grid(1,2,4096)];MU=raw(G).mean(0);z=raw(G)-MU;l,V=eigh(z.T@z/len(z));l=l[::-1];V=V[:,::-1]
for j in range(10):V[:,j]*=np.sign(V[np.argmax(abs(V[:,j])),j])
T=V/np.sqrt(np.maximum(l,.005));K=np.diag(l/np.maximum(l,.005));S=np.diag(np.sqrt(np.diag(K)));SI=np.diag(1/np.diag(S))
def phi(x):return (raw(x)-MU)@T
Z=phi(O);KO=Z.T@Z/len(Z);amp,Q=eigh(SI@KO@SI);Qs=Q[:,amp<=20];assert Qs.shape[1]>=4
def main(x):
 x=np.clip(x,-1,1);return np.column_stack([np.ones(len(x)),np.stack([eval_legendre(j,x)*np.sqrt(2*j+1) for j in range(1,6)],-1).reshape(len(x),40)])
def primitive(r,fam):
 t=r.choice(FAMS[:3]) if fam=='mixed' else fam
 if t=='smooth':
  a,b=r.uniform(.6,3.8),r.uniform(-1.2,1.2);return lambda x:np.tanh(a*(x-b))
 if t=='local':
  a,b=r.uniform(1.5,13),r.uniform(-1.2,1.2);return lambda x:np.exp(-a*(x-b)**2)
 a,b=r.uniform(.6,4.8),r.uniform(-np.pi,np.pi);return lambda x:np.sin(a*x+b)
def factor(r,fam):
 fs=[primitive(r,fam) for _ in range(2)];w=r.normal(size=2)
 def f(x):return w[0]*fs[0](x)+w[1]*fs[1](x)
 v=f(G);m=v.mean();s=max(v.std(),.05);return lambda x:(f(x)-m)/s
def task(seed,d,fam):
 r=np.random.default_rng(seed);supp=r.choice(d,8,replace=False);b=r.normal(size=41);b[0]=0;b*=.6/np.linalg.norm(b);fs=[[(factor(r,fam),factor(r,fam)) for k in range(2)] for p in range(3)];w=r.normal(size=(3,2));w*=.8/np.linalg.norm(w);out=[]
 for n,o in [(768,False),(1024,False),(512,True)]:
  x=(r.choice([-1.,1.],size=(n,d))*r.uniform(1,2,size=(n,d)) if o else r.uniform(-1,1,(n,d)))[:,supp];m=main(x);y=m@b
  for p in range(3):
   for k,(f,g) in enumerate(fs[p]):y+=w[p,k]*f(x[:,2*p])*g(x[:,2*p+1])
  out.append((x,m,y))
 return out,supp
def specs(seed,n):
 r=np.random.default_rng(seed);return [(int(r.integers(0,2**63)),d,f) for d in DIMS for f in FAMS for _ in range(n)]
def tensors(x,B):
 f=phi(x[:,:6])@B;return np.einsum('npi,npj->npij',f[:,0::2],f[:,1::2]).reshape(len(x),-1)
def residual(m,z,y):
 q,_=np.linalg.qr(m,mode='reduced');return z-q@(q.T@z),y-q@(q.T@y)
def energy(cs):
 a=np.zeros((10,10))
 for c in cs:a+=(c@c.T+c.T@c)/max(np.sum(c*c),1e-30)
 return a/len(cs)
def top(a,k):return eigh(a)[1][:,-k:][:,::-1]
def orth(b):return SI@np.linalg.qr(S@b)[0]
def learn():
 rc=[];fc=[]
 for seed,d,f in specs(20261210601,4):
  x,m,y=task(seed,d,f)[0][0];z,yr=residual(m,tensors(x,np.eye(10)),y);h=z.T@z;g=z.T@yr;rc.extend(np.linalg.solve(h+np.eye(300)*(.005*N),g).reshape(3,10,10));v=np.tile(np.outer(np.diag(SI),np.diag(SI)).ravel(),3);fc.extend(np.linalg.solve(h*v[:,None]*v[None,:]+np.eye(300)*(.005*N),g*v).reshape(3,10,10))
 M=energy([S@c@S for c in rc]);Mr=energy(fc);stable=lambda M:Qs@top(Qs.T@M@Qs,4);fixed=np.eye(10)[:,:4];B={'fixed':fixed,'coefficient':top(energy(rc),4),'metric':SI@top(M,4),'stable_metric':SI@stable(M),'stable_fixed':SI@Qs@(Qs.T@S@fixed),'metric_ridge':SI@top(Mr,4),'stable_metric_ridge':SI@stable(Mr)};return {k:orth(v) for k,v in B.items()},np.array(rc),np.array(fc)
def solve(h,g):
 l,V=eigh((h+h.T)*.5);k=l>max(l[-1]*1e-12,1e-14);return V[:,k]@((V[:,k].T@g)/l[k])
def fit(train,B):
 x,m,y=train;z=tensors(x,B);zr,yr=residual(m,z,y);h=zr.T@zr;g=zr.T@yr;C=solve(h,g).reshape(3,4,4);u,s,vh=np.linalg.svd(C,full_matrices=False);U=u[:,:,:2]*np.sqrt(s[:,:2])[:,None,:];V=vh[:,:2,:].transpose(0,2,1)*np.sqrt(s[:,:2])[:,None,:]
 for _ in range(12):
  V=np.linalg.qr(V)[0];J=np.zeros((48,24))
  for p in range(3):J[p*16:(p+1)*16,p*8:(p+1)*8]=np.kron(np.eye(4),V[p])
  U=solve(J.T@h@J,J.T@g).reshape(3,4,2);U=np.linalg.qr(U)[0];J=np.zeros((48,24))
  for p in range(3):J[p*16:(p+1)*16,p*8:(p+1)*8]=np.kron(U[p],np.eye(4))
  V=solve(J.T@h@J,J.T@g).reshape(3,2,4).transpose(0,2,1)
 C=U@V.transpose(0,2,1);b=np.linalg.lstsq(m,y-z@C.ravel(),rcond=1e-10)[0];return C,b
def chart(C):
 ij=max(itertools.combinations(range(4),2),key=lambda ij:np.prod(np.linalg.svd(C[list(ij)],compute_uv=False)));rr=C[list(ij)];other=[i for i in range(4) if i not in ij];W=C[other]@np.linalg.pinv(rr,rcond=1e-12);rec=np.empty_like(C);rec[list(ij)]=rr;rec[other]=W@rr;return np.r_[rr.ravel(),W.ravel()],ij,rec
def ci(k,n):return [float(beta.ppf(.05,k,n-k+1)) if k else 0.,float(beta.ppf(.95,k+1,n-k)) if k<n else 1.]
def run():
 t=time.perf_counter();B,rc,fc=learn();np.savez(P/'dictionary.npz',**B,mu=MU,T=T,K=K,KO=KO,S=S,amp=amp,stable_vectors=Qs,rawcs=rc,functional_cs=fc);diag={k:{'gram_cond':float(np.linalg.cond(v.T@K@v)),'max_amp':float(eigh(v.T@KO@v,v.T@K@v,eigvals_only=True)[-1])} for k,v in B.items()};print('dictionary',json.dumps(diag),flush=True);print('dictionary seal',hashlib.sha256((P/'dictionary.npz').read_bytes()).hexdigest(),flush=True)
 rows=[];full=[];compact=[];pivots=[];supports=[];seeds=[]
 for i,(seed,d,f) in enumerate(specs(20261210602,32)):
  data,supp=task(seed,d,f);supports.append(supp);seeds.append(seed)
  for name in ARMS:
   s=time.perf_counter();C,b=fit(data[0],B[name]);elapsed=time.perf_counter()-s;ch=[chart(c) for c in C];Cr=np.array([a[2] for a in ch]);packed=np.r_[b,*[a[0] for a in ch]];assert len(packed)==77;mse=[];diff=0.
   for x,m,y in data:
    z=tensors(x,B[name]);pred=m@b+z@C.ravel();pr=m@b+z@Cr.ravel();mse.append(float(np.mean((pr-y)**2)));diff=max(diff,float(np.max(abs(pr-pred))))
   rows.append(dict(seed=seed,d=d,family=f,arm=name,train=mse[0],inside=mse[1],outside=mse[2],fit_seconds=elapsed,chart_max_diff=diff));full.append(np.r_[b,C.ravel()]);compact.append(packed);pivots.append([a[1] for a in ch])
  if (i+1)%64==0:print('completed',i+1,'seconds',round(time.perf_counter()-t,2),flush=True)
 with open(P/'per_task.csv','w') as f:w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
 np.savez_compressed(P/'coefficients.npz',full=full,compact=compact,pivot_rows=pivots,support=supports,arms=ARMS,seeds=seeds)
 e=np.array([[r['inside'],r['outside']] for r in rows]).reshape(-1,len(ARMS),2);idx={k:i for i,k in enumerate(ARMS)};good=np.all(e[:,idx['stable_metric'],None,:]<=.8*e[:,[idx['coefficient'],idx['fixed']]],axis=(1,2));k=int(good.sum());n=len(good);pairs={}
 for a in ARMS:
  for b in ARMS:
   if a==b:continue
   aa=e[:,idx[a]];bb=e[:,idx[b]];pairs[a+' vs '+b]={'median_reduction':np.median(1-aa/bb,axis=0).tolist(),'wins':np.sum(aa<bb,axis=0).tolist(),'both_20':int(np.all(aa<=.8*bb,axis=1).sum())}
 rng=np.random.default_rng(20261210603);err=[];eq=[]
 for _ in range(100):
  C=rng.normal(size=(10,10));L=C-rng.normal(size=(10,10));a=np.sum((S@L@S)**2);b=np.einsum('ij,kl,ik,jl',L,L,K,K);err.append(abs(a-b)/max(a,1e-30));q,_=np.linalg.qr(rng.normal(size=(10,10)));H=q@np.diag(np.geomspace(.5,2,10))@q.T;Hi=np.linalg.inv(H);Cp=Hi.T@C@Hi;xp=phi(G[::32]);old=np.einsum('ni,ij,nj->n',xp,C,xp[::-1]);new=np.einsum('ni,ij,nj->n',xp@H.T,Cp,xp[::-1]@H.T);eq.append(np.max(abs(old-new)))
 summary={'protocol_sha256':hashlib.sha256((P/'protocol.md').read_bytes()).hexdigest(),'arms':ARMS,'n':n,'primary':{'success':k,'one_sided_95_bounds':ci(k,n),'hoeffding_upper':min(1.,k/n+np.sqrt(np.log(20)/(2*n))),'decision':'PASS' if ci(k,n)[0]>.5 else ('FAIL' if ci(k,n)[1]<.5 else 'UNCERTAIN')},'median_mse':dict(zip(ARMS,np.median(e,axis=0).tolist())),'pairs':pairs,'dictionary':diag,'ambient_amp':amp.tolist(),'stable_dim':Qs.shape[1],'strata':[{'d':d,'family':f,'success':int(good[i*32:(i+1)*32].sum()),'median_mse':dict(zip(ARMS,np.median(e[i*32:(i+1)*32],axis=0).tolist()))} for i,(d,f) in enumerate((d,f) for d in DIMS for f in FAMS)],'max_chart_prediction_diff':max(r['chart_max_diff'] for r in rows),'metric_identity_relative_max':max(err),'basis_change_prediction_abs_max':max(eq),'fit_count':len(rows),'wall_seconds':time.perf_counter()-t,'environment':{'python':platform.python_version(),'numpy':np.__version__,'scipy':scipy.__version__,'platform':platform.platform(),'threads':1,'dtype':'float64','train_batch':768}}
 (P/'summary.json').write_text(json.dumps(summary,indent=2));print(json.dumps({k:summary[k] for k in ['primary','median_mse','max_chart_prediction_diff','wall_seconds']}),flush=True)
if __name__=='__main__':run()
