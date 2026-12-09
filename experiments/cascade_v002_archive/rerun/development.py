"""Prior cascade-v001 reanalysis; pass the path to extracted frozen_fits.json.gz."""
import nested_init as b,numpy as np,json,gzip,sys,hashlib
from pathlib import Path
p=Path(sys.argv[1]);oo=json.load(gzip.open(p,'rt'));assert len(oo)==192
rows=[]
for o in oo:
 t=o['task'];d=b.make_data(t,True);rr=[]
 for a in (o['baseline_direct'],o['cascade']['staged_random']):
  f=a['fits'][a['selected']];rr.append([b.risk(f['train']),b.risk(f['val']),b.risk(b.errors(b.predict(f['p'],d['xt']),d['yt'])),b.risk(b.errors(b.predict(f['p'],d['xo']),d['yo'])),a['cpu_seconds']])
 rows.append(rr)
a=np.array(rows);D,S=a[:,0],a[:,1];dp=np.all(D[:,1:4]<=1,axis=1);out={}
for n,e in [('loose',S[:,1]<=1),('strict',np.max(S[:,:2],axis=1)<=.2)]:
 z=np.where(e[:,None],S,D);full=np.all(z[:,1:4]<=1,axis=1);out[n]=dict(early=int(e.sum()),inside=int(np.all(z[:,1:3]<=1,axis=1).sum()),full=int(full.sum()),harm=int((dp&~full).sum()),cpu_ratio=float((S[:,4]+(~e)*D[:,4]).mean()/D[:,4].mean()))
out['source_sha256']=hashlib.sha256(p.read_bytes()).hexdigest();out['scope']='development, retrospective reuse of measured component costs';print(json.dumps(out,indent=2))
