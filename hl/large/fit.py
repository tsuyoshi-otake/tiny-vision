"""Train depth-six ensembles with several crop targets, using only train2017."""
import ctypes as C, hashlib, json, sys, time
from pathlib import Path
import numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'round2'))
from boost import read

# ntrees, objective, regularizer, step, seeds, seeds per level, pos cap, negative count
grid=[(384,0,7800,8,3584,240,14,34000),(384,1,10200,8,3584,272,14,38000),
      (384,2,6500,8,4096,224,15,40000),(384,3,4600,7,3584,256,16,41000)]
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
    rng=np.random.default_rng(30411+j)
    best=quality.max(axis=1)
    q=[quality[:,1],best,quality[:,:2].max(axis=1),quality[:,1]][mode]
    y=q>=[530,555,550,595][mode]
    neg=np.flatnonzero((q<[400,425,410,460][mode])&(best<495))
    hard=neg[np.argsort(-meta[neg,4],kind='stable')[:18000]]
    take=np.union1d(hard,rng.choice(neg,negatives,replace=False))
    # In two variants, sample extra near-miss windows that look like upright people.
    if mode in (1,3):
        border=np.flatnonzero((best>=350)&(best<455)&(meta[:,4]>=210000))
        take=np.r_[take,border[:7000]]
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
    trees=np.zeros((nt,253),np.uint8)
    print('training',j,len(indices),len(pos),flush=True)
    t=time.monotonic()
    lib.learn(ptr(w),ptr(indices),ptr(target),len(indices),ptr(seeds),f,nt,step,reg,int(mode!=3),use,8131+j,ptr(trees))
    trees.tofile(run/f'forest{j}')
    pred=np.empty((len(dm),nt),np.int8)
    lib.predict(ptr(dev),len(dev),ptr(trees),nt,ptr(pred))
    np.save(run/f'votes{j}.npy',pred)
    print('finished',j,int(time.monotonic()-t),hashlib.sha256(trees.tobytes()).hexdigest(),flush=True)
    del pred
