"""Retain V2 spatial/color evidence, append a 12-way learned nonlinear residual."""
from pathlib import Path
import numpy as np, train
from scipy.special import expit
from scipy.optimize import minimize
import os,sys
root=Path(__file__).resolve().parent
b=(root/'v2.bin').read_bytes()
book=train.book(2).astype(float)
base=book[np.frombuffer(b[32:],dtype='u1')].ravel()/50
def learned(x,y,epochs,seed=42):
    rng=np.random.default_rng(seed)
    v=base.astype('f')
    z=x@v
    m=x.mean(0)
    scale=np.maximum(.16,x.std(0));scale[0]=1;m[0]=0
    X=(x-m)/scale
    k=12
    a=rng.normal(0,.09,(69,k)).astype('f')
    first=np.zeros_like(a);second=np.zeros_like(a)
    step=0
    for epoch in range(epochs):
      for indices in np.array_split(rng.permutation(len(y)),42):
        xx=X[indices]; yy=y[indices];step+=1
        h=np.tanh(xx@a[:68]);loss=expit(z[indices]+h@a[68])-yy
        grad=np.empty_like(a)
        grad[:68]=xx.T@((loss[:,None]*a[68])*(1-h*h))
        grad[68]=h.T@loss
        grad=grad/len(indices)+a*.00033
        first*=.9;first+=.1*grad
        second*=.995;second+=.005*grad*grad
        a-=((.008 if epoch<epochs*.75 else .0025)*first/(np.sqrt(second)+1e-7))
      if epoch in ((3,10,19,35,59,epochs-1) if epochs==64 else (79,95,111,epochs-1)):
        W=a[:68]/scale[:,None]; W[0]-=m@W
        yield epoch+1,W,a[68].copy()
def quantize(w,H):
    best=None
    for scale in (9,12,16,20,25,32,40,52):
        code=book/scale
        idx=train.pack(w*scale,2)
        r=code[idx].ravel()-w
        for sw in range(4):
            for j in (range(34) if sw%2==0 else reversed(range(34))):
                sl=slice(2*j,2*j+2)
                ds=code-code[idx[j]]
                e=ds@(2*H[sl]@r)+(ds@H[sl,sl]*ds).sum(-1)
                pick=e.argmin()
                r[sl]+=ds[pick]
                idx[j]=pick
        val=r@H@r
        if best is None or val<best[0]:best=val,idx,scale
    return best[1:]
def pack(x,y,W):
    # Hidden-unit weight vectors use unsigned byte seeds and one scale each.
    H=x.T@x/len(x)+np.eye(68)*1.e-4
    seeds=[];scales=[]
    for w in W.T:
        codes,scale=quantize(w,H)
        seeds.extend(codes);scales.append(scale)
    q=(book[seeds].reshape(12,68)/np.asarray(scales)[:,None]).T
    result=b+bytes(seeds)+bytes(scales)
    h=np.tanh(x@q);base_scores=x@base
    def obj(c):
        t=base_scores+h@c
        return np.logaddexp(t,0).sum()-y@t+10*c@c,h.T@(expit(t)-y)+20*c
    c=minimize(obj,np.zeros(12),jac=True,method='L-BFGS-B').x
    H=h.T@h/len(h)
    best=None
    for scale in np.linspace(.58,1.6,60)*63/np.max(abs(c)):
        code=book/scale
        idx=train.pack(c*scale,2)
        r=code[idx].ravel()-c
        for _ in range(3):
            for j in range(6):
                sl=slice(2*j,2*j+2)
                ds=code-code[idx[j]]
                e=ds@(2*H[sl]@r)+(ds@H[sl,sl]*ds).sum(-1)
                pick=e.argmin()
                r[sl]+=ds[pick]
                idx[j]=pick
        val=r@H@r
        if best is None or val<best[0]:best=val,idx,scale
    return result+best[1].tobytes()+np.float32(50/best[2]).tobytes()
if __name__=='__main__':
    data=np.load(root/'sample.npz')
    x,y=data['x'],data['y']
    print('data',x.shape,flush=True)
    for epoch,w,u in learned(x,y,int(sys.argv[1]) if len(sys.argv)>1 else 64):
        result=pack(x,y,w)
        assert len(result)==496
        (root/('e%d.bin'%epoch)).write_bytes(result)
        print(epoch,flush=True)
