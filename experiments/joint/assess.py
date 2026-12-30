"""Score single-view development predictions with one fixed threshold per model."""
import os
for key in ('OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','OMP_NUM_THREADS'):os.environ[key]='1'
from pathlib import Path
import json
import numpy as np
root=Path(os.getenv('T8','.'))
out=Path(os.getenv('V8_POST','.' ))
def overlaps(box,targets):
 x,y,w,h=map(float,box); vals=[]
 for g in targets:
  iw=max(0,min(x+w,g['x']+g['w'])-max(x,g['x']))
  ih=max(0,min(y+h,g['y']+g['h'])-max(y,g['y']))
  vals.append(iw*ih/(w*h+g['w']*g['h']-iw*ih))
 return vals
class Dev:
 def __init__(self):
  arr=[]; n=[];group=[];gts=[];ign=[];sid=0;ims=[]
  for j,key in enumerate(('dev4','dev','dev5','bgdev6')):
   rows=[json.loads(l) for l in (root/(key+'-0.jsonl')).read_text().splitlines()]
   a=np.fromfile(out/(key+'.dev'),'<f4').reshape(-1,338)
   arr.append(a)
   n.append(sum(len(r['gt'])for r in rows))
   for r in a:
    i=int(r[0]);q=rows[i]
    labels=[(v,k)for k,v in enumerate(overlaps(r[1:5],q['gt']))if v>=.5]
    gts.append([(sid+i)*100+k for v,k in sorted(labels,reverse=True)])
    ign.append(max(overlaps(r[1:5],q['ignore'])or[0])>=.5)
    group.append(j);ims.append(sid+i)
   sid+=len(rows)
  z=np.concatenate(arr)
  self.x=np.ascontiguousarray(z[:,6:])
  self.log=z[:,5].copy()
  self.n=np.array(n);self.group=np.array(group);self.labels=gts;self.ign=np.array(ign)
  self.ims=np.array(ims)
  self.matched=np.flatnonzero([len(v)>0 for v in gts])
 def measure(self,scores,threshold=None):
  order=np.argsort(-scores)
  hit=np.zeros(len(order),bool);seen=set()
  for i in self.matched[np.argsort(-scores[self.matched])]:
   for j in self.labels[i]:
    if j not in seen:hit[i]=True;seen.add(j);break
  idx=order[(~self.ign|hit)[order]]
  n=sum(self.n);p=self.group[idx];y=hit[idx];sc=scores[idx]
  k=np.arange(1,len(idx)+1);tp=y.cumsum();bg=(p==3).cumsum()
  fa=200*tp/(n+k-bg);fb=200*tp/(n+k);obj=.5*(fa+fb)
  ap=(np.maximum.accumulate((tp/(k-bg).clip(min=1))[::-1])[::-1]*y).sum()*100/n
  if threshold is None:
   # Robustly choose on a .05 grid instead of picking the last tied prediction.
   th=np.arange(-25,26)*.05
   m=np.searchsorted(-sc,-th,'right')-1
   sel=np.argmax(obj[m]);j=m[sel];threshold=th[sel]
  else:j=np.searchsorted(-sc,-threshold,'right')-1
  sub=[200*np.sum((p[:j+1]==g)&y[:j+1])/(self.n[g]+(p[:j+1]==g).sum()) for g in range(3)]
  return np.round([obj[j],threshold,fa[j],fb[j],tp[j],k[j]-tp[j]-bg[j],bg[j],*sub,ap],3)
 def calibrate(self,z):
  return max(((self.measure(z+np.clip(s*self.log,-.5,.5)),s)for s in [0,.4,.8,1.2,1.5,1.8,2.2]),key=lambda x:x[0][0])
def fmt(v):return ' '.join(map(str,v))
def nibble(buf):
 t=np.frombuffer(buf,'u1');q=np.stack([t&15,t>>4],1).ravel().astype('f')
 q[q>=8]-=16
 return q
def unpack(buf,d):
 v=nibble(buf[:-6]);s,b,k=np.frombuffer(buf[-6:],'<f2').astype('f')
 return d@v*s+b,k
def v7(blob,x):
 n=len(blob)-120;y=0
 for j in range(0,n,60):
  u,v=unpack(blob[j:j+60],x[:,:108])
  y+=v*np.tanh(u)
 s,gain,off=np.frombuffer(blob[-8:-2],'<f2').astype('f')
 return x[:,108:]@nibble(blob[-120:-8])*s+y*gain+off
if __name__=='__main__':
 dev=Dev()
 import sys
 blob=Path(sys.argv[1]).read_bytes()
 if len(blob)%60==5:blob=blob[:-5]
 z=v7(blob,dev.x)
 print('post bytes', len(blob), 'GT count', dev.n)
 print('mode strength meanF1 threshold dev449F1 mixedF1 TP FP bgFP dev4F1 devF1 dev5F1 AP')
 print('fixed',blob[-1]*.01,fmt(dev.measure(z+np.clip(blob[-1]*.01*dev.log,-.5,.5),(blob[-2]-128)*.01)))
 m,s=dev.calibrate(z)
 print('tuned',s,fmt(m))
