"""Train four robust regressors for the edges of a person, on training images only."""
from pathlib import Path
import ctypes as C, json, sys, hashlib
from decimal import Decimal
import numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'round2'))
from boost import read, transform

root,run=map(Path,sys.argv[1:3])
buf=(root/'labels.json').read_bytes()
assert hashlib.sha256(buf).hexdigest()=='ecd0dadda9a6a22f314706c2ca32345c0b29b3569e0be600bc62a08177231076'
train=[r for i,r in enumerate(json.loads(buf,parse_float=Decimal)) if i%10]
w,m,counts=read(run,'train')
dev,dm,_=read(run,'dev')
lib=C.CDLL(str(run.resolve()/'learn.so'))
P,I=C.c_void_p,C.c_int
lib.learn.argtypes=[P,P,P,I,P,I,I,I,I,I,I,C.c_uint,P]
lib.learn.restype=None
lib.predict.argtypes=[P,I,P,I,P]
lib.predict.restype=None
def ptr(a):return a.ctypes.data
# Find matched proposals using two aspect ratios. Limit examples per photo.
rng=np.random.default_rng(12319)
boxes=[transform(m,k).astype(np.int64)*100 for k in (1,2)]
start=0
ids=[]
targets=[]
for g,n in zip(train,counts,strict=True):
    best=np.zeros(n,np.int32)
    tgt=np.zeros((n,4),np.int64)
    for b in g['gt']:
        u,v,r,s=(round(x*100) for x in b[:4])
        for spec in boxes:
            x,y,a,h=spec[start:start+n].T
            z=np.maximum(0,np.minimum(x+a,u+r)-np.maximum(x,u))*np.maximum(0,np.minimum(y+h,v+s)-np.maximum(y,v))
            q=1000*z//(a*h+r*s-z)
            mask=q>best
            tgt[mask]=[u,v,u+r,v+s]
            best[mask]=q[mask]
    ix=np.flatnonzero(best>=400)
    use=rng.choice(ix,min(len(ix),36),replace=False)
    ids.extend(start+use)
    targets.extend(tgt[use])
    start+=n
ix=np.array(ids,np.int32)
x,y,a,b=m[ix,:4].astype(np.int64).T*100
base=np.stack((x,y,x+a,y+b),axis=1)
size=np.stack((a,b,a,b),axis=1)
goal=((np.array(targets)-base)*128+size//2)//size
print('edge samples',len(ix),flush=True)
for j in range(4):
    rng=np.random.default_rng(4681+j)
    y=goal[:,j].clip(-96,96).astype(np.int32)
    seeds=np.r_[np.arange(12),rng.choice(np.arange(12,65536),3060,replace=False)].astype(np.int32)
    trees=np.zeros((72,253),np.uint8)
    lib.learn(ptr(w),ptr(ix),ptr(y),len(ix),ptr(seeds),len(seeds),72,11,6300,-1,256,101+j,ptr(trees))
    trees.tofile(run/f'edge{j}')
    pred=np.empty((len(dm),72),np.int8)
    lib.predict(ptr(dev),len(dev),ptr(trees),72,ptr(pred))
    np.save(run/f'shift{j}.npy',pred.sum(axis=1,dtype=np.int32))
    print(j,hashlib.sha256(trees.tobytes()).hexdigest(),flush=True)
