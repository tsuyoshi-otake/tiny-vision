from pathlib import Path
import numpy as np
from scipy.special import expit
from scipy.optimize import minimize
import sys
def head(inp):
 rows=np.fromfile(inp,'<f').reshape(-1,361)
 X=rows[:,1:].astype('d')
 y=rows[:,0].astype('d')
 mu=X.mean(0)
 sd=X.std(0).clip(.15)
 z=np.ascontiguousarray(np.c_[(X-mu)/sd,np.ones(len(X))])
 def fn(w):
  u=z@w
  val=np.logaddexp(0,u).sum()-y@u
  grad=z.T@(expit(u)-y)
  reg=120
  grad[:-1]+=reg*w[:-1]
  return val+.5*reg*(w[:-1]@w[:-1]),grad
 fit=minimize(fn,np.zeros(z.shape[1]),jac=True,method='L-BFGS-B',options={'ftol':1e-10,'maxiter':300})
 assert fit.success,fit.message
 a=fit.x[:-1]/sd
 out=[];scales=[]
 for lo,hi in [(0,320),(320,360)]:
  b=a[lo:hi];s=np.float32(abs(b).max()/127)
  out.append(np.rint(b/s).astype('i1'));scales.append(s)
 w=np.concatenate([k.astype('d')*s for k,s in zip(out,scales)])
 bias=fit.x[-1]-w@mu
 return np.concatenate(out).tobytes()+np.array([*scales,bias],'<f').tobytes()
if __name__=='__main__':Path(sys.argv[2]).write_bytes(head(sys.argv[1]))
