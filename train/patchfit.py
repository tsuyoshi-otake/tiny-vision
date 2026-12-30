"""Fit a compact second stage with HOG, color and a frozen first-stage score.
Use only train5, crowd, train6 and neg6. The dev-selected threshold and
contour coefficient are integrated into the last two bytes.
"""
import os
for variable in ('OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','OMP_NUM_THREADS'):os.environ[variable]='1'
from pathlib import Path
import numpy as np
from scipy.special import expit
from scipy.optimize import minimize
root=Path(os.getenv('POST_FEATURES',os.getenv('T6','/mnt/m10')))
out=Path(os.getenv('PATCHES',str(root)))
def primary(blob,x):
 a=0
 for i in range(len(blob)//60):
  z=blob[i*60:i*60+60]
  s,b,v=np.frombuffer(z[-6:],'<f2').astype('f')
  t=np.frombuffer(z[:-6],'u1')
  q=np.stack([t&15,t>>4],1).ravel().astype('f')
  q[q>=8]-=16
  a+=np.tanh(x[:,np.arange(108)]@q*s+b)*v
 return a
def data(blob):
 fit=[];meta=[]
 for key in ['train5','crowd','train6','neg6']:
  for j in range(3):
   k=key+'-'+str(j)
   a=np.memmap(root/(k+'.feat'),'f','r').reshape(-1,120)
   u=np.memmap(root/(k+'.vec'),'f','r').reshape(-1,224)
   assert len(a)==len(u)
   q=primary(blob,a[:,8:116])
   keep=(a[:,3]<.5)|(a[:,2]>=.5)
   fit.append(u[keep])
   meta.append(np.stack([q[keep],a[keep,2],np.full(keep.sum(),key=='neg6','f')],1))
 return np.concatenate(fit),np.concatenate(meta)
def logistic(x,y,wt,reg=30):
 mu=x.mean(0);sd=np.maximum(.18,x.std(0));xx=x-mu;xx/=sd
 def objective(w):
  v=w.astype('f')
  r=xx@v[:-1]+v[-1]
  delta=(expit(r)-y)*wt
  f=wt@(np.logaddexp(0,r)-y*r)+.5*reg*(v[:-1]@v[:-1])
  grad=np.r_[xx.T@delta+reg*v[:-1],delta.sum()]
  return float(f),grad.astype('d')
 u=minimize(objective,np.zeros(x.shape[1]+1),method='L-BFGS-B',jac=True,options=dict(maxiter=55,ftol=1e-6)).x
 v=u[:-1]/sd
 return v,u[-1]-mu@v
def codebook(x,w,bits):
 hi=2**(bits-1)-1
 H=x.T@x/len(x)+np.eye(x.shape[1])*.001
 best=None
 for s in np.linspace(.52,1.12,12)*max(abs(w))/hi:
  v=w/s
  q=np.clip(np.rint(v),-hi-1,hi)
  for j in range(5):
   for i in range(len(v)):
    q[i]=max(-hi-1,min(hi,round(q[i]+H[i]@(v-q)/H[i,i])))
  cost=(w-q*s)@H@(w-q*s)
  if best is None or cost<best[0]:best=cost,q,s
 _,q,s=best
 return q.astype('i1'),np.float16(s)

if __name__=='__main__':
 base=(root/'post.bin').read_bytes()
 assert len(base) in [120,240,300]
 x,labels=data(base)
 score=labels[:,0]
 y=(labels[:,1]>=.5).astype('f')
 wt=np.where(labels[:,2]>.5,.4,1.).astype('f')
 v,b=logistic(np.c_[x,score],y,wt,30)
 mu=x.mean(0)
 q,s=codebook(x-mu,v[:-1],4)
 bias=b+mu@(v[:-1]-q*s)
 packed=((q[::2]&15)|((q[1::2]&15)<<4)).astype('u1').tobytes()
 blob=base+packed+np.array([s,v[-1],bias],'<f2').tobytes()+bytes([128-42,150])
 assert len(blob)==len(base)+120
 (out/'patchrank.bin').write_bytes(blob)
 print('candidates',len(x),'positives',int(y.sum()),'bytes',len(blob))
