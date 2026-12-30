"""Train compact 2-class classifier and pick from the development split only."""
import os
os.environ["OPENBLAS_NUM_THREADS"]="1"
os.environ["OMP_NUM_THREADS"]="1"
import argparse, struct
from pathlib import Path
import numpy as np
from sklearn.linear_model import LogisticRegression
from features import read, matrix

def codebook(k):
    # Keep only the low 64 bits; two's-complement arithmetic right shift.
    a=np.arange(33,289,dtype=np.int64)
    return a[:,None]**np.arange(14,14+k,dtype=np.int64) >> 57

def decode(encoded):
    k,hi,b = struct.unpack_from("<BBh",encoded)
    use='HRBSED' if hi else 'LRBSED'
    w=codebook(k)[np.frombuffer(encoded[4:],dtype=np.uint8)].ravel()
    assert len(w)==(288 if hi else 192)
    return use,w,b

def fit(d,y,hi,k,c):
    X=matrix(d,'HRBSED' if hi else 'LRBSED')
    clf=LogisticRegression(C=c,tol=1e-8,max_iter=500).fit(X,y)
    target=clf.coef_[0]
    logits=clf.decision_function(X)
    curvature=1/(2+2*np.cosh(logits))
    mu=np.average(X,weights=curvature,axis=0)
    centered=X-mu
    H=centered.T@(curvature[:,None]*centered)+np.eye(len(target))/c
    codes=codebook(k).astype(float)
    best=None
    # Minimize the local quadratic approximation under a discrete weight constraint.
    for q in [.8,1.,1.2,1.5]:
        scale=np.max(np.abs(target))/63*q
        desired=target/scale
        v=desired.reshape(-1,k)
        idx=np.argmin(((codes[:,None]-v[None])**2).sum(axis=-1),axis=0)
        residual=codes[idx].ravel()-desired
        for epoch in range(12):
            changed=False
            for i in range(len(idx)):
                j=i if epoch%2==0 else len(idx)-1-i
                slice_=slice(j*k,j*k+k)
                delta=codes-codes[idx[j]]
                cost=(delta@H[slice_,slice_]*delta).sum(1)+2*delta@(H[slice_]@residual)
                a=cost.argmin()
                if cost[a]<-1e-6:
                    idx[j]=a
                    residual[slice_]+=delta[a]
                    changed=True
            if not changed:break
        rank=scale**2*(residual@H@residual)
        if best is None or rank<best[0]:
            w=codes[idx].ravel()
            bias=int(round(16*(clf.intercept_[0]/scale-mu@residual)))
            encoded=struct.pack('<BBh',k,hi,bias)+bytes(idx.astype(np.uint8))
            best=(rank,encoded,scale)
    return best[1],best[2]

def main():
    p=argparse.ArgumentParser()
    p.add_argument('root',type=Path,help='JPEG directory with labels.csv')
    p.add_argument('--out',type=Path,default=Path(__file__).parent/'portrait.bin')
    opt=p.parse_args()
    train,y=read(opt.root,0,504)
    dev,z=read(opt.root,504,672)
    assert len(y)==504 and len(z)==168
    best=None
    for hi,k in ((0,2),(0,3),(0,4),(1,3),(1,4)):
        for c in (.03,.1,.3,1.):
            encoded,scale=fit(train,y,hi,k,c)
            use,w,b=decode(encoded)
            scores=matrix(dev,use)@w*16+b
            acc=((scores>0)==(z>0)).mean()
            loss=np.logaddexp(0.,-z*scores*scale/16.).mean()
            rank=acc-.3*loss-.00025*len(encoded)
            print(use,k,c,len(encoded),round(float(acc),4),round(float(loss),4),round(float(rank),4))
            if best is None or rank>best[0]:best=(rank,encoded,use,k,c,int(round(acc*len(z))))
    print('Chosen',best[2:])
    opt.out.write_bytes(best[1])
if __name__=='__main__':main()
