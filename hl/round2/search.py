"""Search the decision program on the fixed 180-image development fold only."""
import ctypes as C, json, sys, random
from pathlib import Path
from decimal import Decimal
import numpy as np
from boost import read
from shape import columns
root,run=map(Path,sys.argv[1:3])
max_trees=int(sys.argv[3]) if len(sys.argv)>3 else 30
buf=(root/'labels.json').read_bytes()
import hashlib
assert hashlib.sha256(buf).hexdigest()=='ecd0dadda9a6a22f314706c2ca32345c0b29b3569e0be600bc62a08177231076'
dev=json.loads(buf,parse_float=Decimal)[::10]
gt=np.array([[round(c*100) for c in b] for g in dev for b in g['gt']+g['ignore']],np.int32)
ng=np.array([[len(g['gt']),len(g['ignore'])] for g in dev],np.int32)
assert ng[:,0].max()<=256 and len(dev)==180
raw,meta,counts=read(run,'dev')
mask=meta[:,4]>=165000
counts=np.array([a.sum() for a in np.split(mask,np.cumsum(counts)[:-1])],np.int32)
meta=meta[mask]
x=columns(meta)
shapes=np.load(run/'shape.npy')
def route(t):
    node=np.zeros(len(x),np.int32)
    for _ in range(2):
        y=t[3*node]
        cut=t.view('i1')[3*node+2]
        node=2*node+1+(x[np.arange(len(x)),y]>cut)
    return t[9+node-3]
kinds=np.stack([route(t) for t in shapes])
grid=json.load(open(run/'boost_grid.json'))
if len(sys.argv)>4:grid=grid[:int(sys.argv[4])]
votes=np.stack([np.load(run/f'leaf{j}.npy')[mask].cumsum(axis=1,dtype=np.int16) for j in range(len(grid))])
P,I=C.c_void_p,C.c_int
lib=C.CDLL(str(run.resolve()/'policy.so'))
lib.search.argtypes=[I,P,P,P,I,P,I,P,P,P,P]
lib.search.restype=None
def ptr(x): return x.ctypes.data
def run_many(params):
    p=np.array(params,np.int32)
    assert p.shape[1]==18
    results=np.zeros((len(p),7),np.int32)
    lib.search(len(p),ptr(p),ptr(results),ptr(meta),len(meta),ptr(counts),len(dev),ptr(gt),ptr(ng),ptr(votes),ptr(kinds))
    return [tuple(map(int,v)) for v in results]

opts=[list(range(len(grid))),[14,18,22,24,26,28,30,34,38,40,44,48,52,56,60,64],
      [1,2,3,4,5,6,7,9,12],[165000,175000,185000,195000,205000],[4,6,8,10,12],
      [160000,175000,185000,195000,205000,220000],[-120,-60,0,60,120,200,320],
      [-10000,0,10000,25000,40000,60000],[24,30,34,38,40,44,48,52],[0,2,3,4,5,6,7,8,9],
      [-4,-3,-2,-1,0],[0,1,2,3],[3,4,5,6,7],[1,2,3,4,5,6],
      [0,1,2],[0,1,2,3],[1,2,3,4,5,6],[5,6,7,8,9,10]]
opts[1]=[i for i in opts[1] if i<=max_trees]
rng=random.Random(903)
choice=rng.choice
history={}
def test(r):
    batch=sorted(set(r)-history.keys())
    if not batch:return
    history.update(zip(batch,run_many(batch)))
    a=max(history.values())
    print('policies',len(history),'best Dev F1 ppm/cutoff/TP/FP/small/early/total',a,flush=True)
def winners(limit):
    return sorted(history,key=lambda p:(history[p][0],history[p][4],-p[1]),reverse=True)[:limit]
candidates=[]
for j in opts[0]:
    for length in [min(max_trees,24),max_trees]:
        for gain in [2,4,7]:
            for kind in [0,3,5,8]:
                candidates.append((j,length,gain,175000,8,180000,0,0,40,kind,-3,2,6,3,0,0,5,10))
for _ in range(2100):candidates.append(tuple(map(choice,opts)))
test(candidates)
for generation in range(6):
    elite=winners(70)
    r=[]
    for i in range(680):
        p=list(choice(elite))
        for k in range(1+i%5):
            j=rng.randrange(len(p))
            p[j]=choice(opts[j]) if k%3!=2 else choice(elite)[j]
        r.append(tuple(p))
    test(r)
def row(p):
    a=history[p]
    keys=['set','NT','GAIN','GATE','EARLY','REJECT','BIAS','SMALL','NMS','shape']
    return dict(dict(zip(keys,p)),FIRST=188,NEXT=255,grow=p[10:14],trim=p[14:18],
                CUTOFF=a[1],f1_ppm=a[0],tp=a[2],fp=a[3],small=a[4],rejects=a[5],checked=a[6])
r=winners(len(history))
best=row(r[0])
report=dict(candidates=len(history),max_trees=max_trees,top=[row(k) for k in r[:12]],
            per_set=[row(next(k for k in r if k[0]==j)) for j in opts[0]])
(run/'search.json').write_text(json.dumps(report,indent=2)+'\n')
(run/'config.json').write_text(json.dumps(best,indent=2)+'\n')
print(best)
