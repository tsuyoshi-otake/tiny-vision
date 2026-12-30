"""Fit the 21-byte post-fusion mask residual, using only previously seen photos."""
import numpy as np
from pathlib import Path
folder=Path(__file__).resolve().parent
K,bg,y,s,*features=np.loadtxt(folder/'ratio.csv',delimiter=',').T
X=np.asarray(features).T; weight=1+bg
def fit(use):
    F=X[use];avg=F.mean(axis=0);std=F.std(axis=0)+1e-7
    A=np.c_[np.ones(len(F)),s[use],(F-avg)/std]
    B=np.zeros(9)
    ridge=np.array([.01,.01,100,100,100,100,100,100,100])
    for _ in range(20):
        p=1/(1+np.exp(-np.clip(A@B,-50,50)))
        g=A.T@((p-y[use])*weight[use])+B*ridge
        H=(A.T*(p*(1-p)*weight[use]))@A+np.diag(ridge)
        d=np.linalg.solve(H,g);B-=d
        if np.max(np.abs(d))<1e-5:break
    c=B[2:]/(std*B[1]);b=-avg@c-.1
    q=np.rint(np.r_[c,b]*32)
    assert np.max(np.abs(q))<128
    return q.astype(np.int8).tobytes()+bytes([64,45,0,75,8,5,10,32,8,2,180,20,10])
if __name__=='__main__':
    weights=fit(K<3)
    assert len(weights)==21
    print(weights.hex())
    (folder.parent/'person'/'ratio.bin').write_bytes(weights)
