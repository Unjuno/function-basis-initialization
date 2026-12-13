from run import *

def verify(lo,hi):
 spec=specs(SEED,32);maxabs=maxrel=maxrank=0.;count=0;maxchart=0.;t=time.perf_counter()
 for start in range(lo,hi,8):
  q=np.load(P/f'shard_{start:03}.npz');assert q['compact'].shape==(8,NC,77) and q['pivots'].shape==(8,NC,3,2)
  maxchart=max(maxchart,float(q['max_chart_diff']))
  for j,(seed,d,fam) in enumerate(spec[start:start+8]):
   data,supp=task(seed,d,fam);assert seed==q['seeds'][j] and np.array_equal(supp,q['support'][j]);compact=q['compact'][j];piv=q['pivots'][j];rr=compact[:,41:].reshape(NC,3,12);mats=np.zeros((NC,3,4,4))
   # independent decode via explicit row assignments, not pack/scatter
   for k in range(NC):
    for p in range(3):
     i0,i1=map(int,piv[k,p]);assert 0<=i0<i1<4;other=sorted(set(range(4))-{i0,i1});r=rr[k,p,:8].reshape(2,4);v=rr[k,p,8:].reshape(2,2);mats[k,p,[i0,i1]]=r;mats[k,p,other]=v@r
   s=np.linalg.svd(mats,compute_uv=False);rank=float(np.max(s[:,:,2]/np.maximum(1.,s[:,:,0])));maxrank=max(maxrank,rank);assert rank<1e-10
   for h,(x,m,y) in enumerate(data):
    f=features(x[:,:6]);pred=m@compact[:,:41].T
    for p in range(3):
     for tid in range(10):
      ix=np.where(COMB[:,p]==tid)[0];l,r=TEMPL[tid];l,r=(r,l) if p==1 else (l,r);lf=f[:,2*p,l];rf=f[:,2*p+1,r];z=(lf[:,:,None]*rf[:,None,:]).reshape(len(x),16);pred[:,ix]+=z@mats[ix,p].reshape(len(ix),16).T
    e=np.mean((pred-y[:,None])**2,axis=0);expected=q['errors'][j,:,h];absdiff=abs(e-expected);rel=absdiff/np.maximum(expected,1e-30);maxabs=max(maxabs,float(absdiff.max()));maxrel=max(maxrel,float(rel.max()));assert np.all(absdiff<=1e-8*np.maximum(1.,expected));count+=len(e)
 out={'lo':lo,'hi':hi,'mse_checks':count,'rank_checks':(hi-lo)*NC*3,'max_abs_mse_diff':maxabs,'max_relative_mse_diff':maxrel,'max_scaled_third_singular_value':maxrank,'max_chart_diff':maxchart,'wall_seconds':time.perf_counter()-t};(P/f'verify_{lo:03}.json').write_text(json.dumps(out,indent=2));print(out,flush=True)
if __name__=='__main__':verify(*map(int,sys.argv[1:]))
