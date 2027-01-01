"""Train depth-four ensembles with several crop targets, using only train2017."""
import ctypes as C, hashlib, json, sys, time
from pathlib import Path
import numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'round2'))
from boost import read

# ntrees, objective, regularizer, step, seeds, seeds per level, pos cap, negative count
grid=[(320,0,7500,10,4096,320,10,32000),(320,1,7500,10,4096,320,12,38000),
      (320,2,4600,9,4096,384,16,40000),(256,3,8000,10,4096,320,12,32000)]
root,run=map(Path,sys.argv[1:3])
assert hashlib.sha256((root/'labels.json').read_bytes()).hexdigest()=='ecd0dadda9a6a22f314706c2ca32345c0b29b3569e0be600bc62a08177231076'
w,meta,counts=read(run,'train')
dev,dm,_=read(run,'dev')
quality=np.load(run/'quality.npy')
assert len(quality)==len(w)
lib=C.CDLL(str(run.resolve()/'learn.so'))
P,I=C.c_void_p,C.c_int
lib.learn.argtypes=[P,P,P,I,P,I,I,I,I,I,I,C.c_uint,P]
lib.learn.restype=None
lib.predict.argtypes=[P,I,P,I,P]
lib.predict.restype=None
def ptr(a):return a.ctypes.data
for j in list(map(int,sys.argv[3:])) or range(len(grid)):
    nt,mode,reg,step,f,use,cap,negatives=grid[j]
    rng=np.random.default_rng(18421+j)
    best=quality.max(axis=1)
    q=[quality[:,1],best,quality[:,:2].max(axis=1),quality[:,1]][mode]
    y=q>=[535,550,550,590][mode]
    neg=np.flatnonzero((q<[390,425,410,440][mode])&(best<495))
    hard=neg[np.argsort(-meta[neg,4],kind='stable')[:12000]]
    take=np.union1d(hard,rng.choice(neg,negatives,replace=False))
    pos=[]
    start=0
    for n in counts:
        ids=np.flatnonzero(y[start:start+n])+start
        pos.extend(rng.choice(ids,min(len(ids),cap),replace=False))
        start+=n
    pos=np.array(pos,np.int32)
    if mode==2:
        pos=np.r_[pos,pos[meta[pos,3]<120]]
    indices=np.sort(np.r_[pos,take]).astype(np.int32)
    target=y[indices].astype(np.int32)
    seeds=np.r_[np.arange(12),rng.choice(np.arange(12,65536),f-12,replace=False)].astype(np.int32)
    trees=np.zeros((nt,61),np.uint8)
    print('training',j,len(indices),len(pos),flush=True)
    t=time.monotonic()
    lib.learn(ptr(w),ptr(indices),ptr(target),len(indices),ptr(seeds),f,nt,step,reg,0,use,1153+j,ptr(trees))
    trees.tofile(run/f'forest{j}')
    pred=np.empty((len(dm),nt),np.int8)
    lib.predict(ptr(dev),len(dev),ptr(trees),nt,ptr(pred))
    np.save(run/f'votes{j}.npy',pred)
    print('finished',j,int(time.monotonic()-t),hashlib.sha256(trees.tobytes()).hexdigest(),flush=True)
    del pred
