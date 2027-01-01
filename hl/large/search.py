"""Search classification, early exit and box adjustment on 180 train2017 development photos."""
import ctypes as C, json, sys, random, hashlib
from pathlib import Path
from decimal import Decimal
import numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'round2'))
from boost import read
root,run=map(Path,sys.argv[1:3])
buf=(root/'labels.json').read_bytes()
assert hashlib.sha256(buf).hexdigest()=='ecd0dadda9a6a22f314706c2ca32345c0b29b3569e0be600bc62a08177231076'
dev=json.loads(buf,parse_float=Decimal)[::10]
gt=np.array([[round(c*100) for c in b] for g in dev for b in g['gt']+g['ignore']],np.int32)
ng=np.array([[len(g['gt']),len(g['ignore'])] for g in dev],np.int32)
assert ng[:,0].max()<=256 and len(dev)==180
raw,meta,counts=read(run,'dev')
mask=meta[:,4]>=150000
counts=np.array([a.sum() for a in np.split(mask,np.cumsum(counts)[:-1])],np.int32)
meta=meta[mask]
edges=np.ascontiguousarray(np.stack([np.load(run/f'shift{j}.npy')[mask] for j in range(4)],axis=1),np.int32)
votes=np.zeros((len(meta),24),np.int16)
for k in range(4):
    data=np.load(run/f'votes{k}.npy',mmap_mode='r')
    for j,n in enumerate([16,96,192,288,384]):
        if n<=data.shape[1]:
            votes[:,6*k+j]=data[:,:n].sum(axis=1,dtype=np.int16)[mask]
I,P=C.c_int,C.c_void_p
lib=C.CDLL(str(run.resolve()/'policy.so'))
lib.search.argtypes=[I,P,P,P,I,P,I,P,P,P,P]
lib.search.restype=None
def ptr(a):return a.ctypes.data
keys='R0 R1 R2 R3 GATE EARLY PRIOR SMALL NMS MIX WIDEN TRIM TOP BIAS PROBE'.split()
opts=[[0,1,2,3,4]]*4+[list(range(150000,230000,10000)),
    [-100,-65,-50,-40,-30,-25,-18,-10,0],[-1,0,1,2,3,5,8,12],[-20000,0,10000,20000,30000,45000],
    [24,28,32,36,40,44,48,52],[0,2,4,6,8,10,12],[-6,-3,0,2,4,6,8,12,16],
    [-8,-4,0,4,8,12,16,24],[-4,-2,0,2,4,6,8],[-120,-60,0,60,120,240],[-160,-110,-90,-75,-60,-45,-30,-20,0]]
rng=random.Random(5045)
choice=rng.choice
history={}
def test(items):
    batch=sorted({p for p in items if 0<sum(p[:4])<=16}-history.keys())
    p=np.array(batch,np.int32)
    assert p.shape[1]==len(keys)
    out=np.zeros((len(p),8),np.int32)
    lib.search(len(p),ptr(p),ptr(out),ptr(meta),len(meta),ptr(counts),len(dev),ptr(gt),ptr(ng),ptr(votes),ptr(edges))
    for item,row in zip(batch,out):
        # Work estimate excludes the four regressors run only on accepted windows.
        cost=16*int(row[6])+80*int(row[7])+(96*sum(item[:4])-96)*int(row[6]-row[5])
        history[item]=tuple(map(int,row))+(cost//180,)
    print(len(history),max(history.values()),flush=True)
def winners(budget=10**9):
    return sorted((p for p,r in history.items() if r[-1]<=budget),
        key=lambda p:(history[p][0],history[p][4],-history[p][-1],-sum(p[:4])),reverse=True)
modes=[(4,0,0,0),(0,4,0,0),(0,0,4,0),(0,0,0,4),(4,4,4,4),(4,4,4,0),(3,3,0,0),(3,3,3,3)]
initial=[m+(gate,-40,6,10000,36,mix,0,0,0,0,probe) for m in modes
         for gate in [160000,180000,195000,210000] for probe in [-120,-60,-30] for mix in [0,8]]
initial.extend(tuple(map(choice,opts)) for _ in range(1650))
test(initial)
for generation in range(9):
    elite=winners()[:55]+winners(70000)[:20]+winners(25000)[:15]
    batch=[]
    for i in range(700):
        p=list(choice(elite))
        for step in range(1+i%5):
            j=rng.randrange(len(p))
            p[j]=choice(opts[j]) if step%3!=2 else choice(elite)[j]
        batch.append(tuple(p))
    test(batch)
def row(p):
    r=history[p]
    return dict(zip(keys,p),CUTOFF=r[1],f1_ppm=r[0],tp=r[2],fp=r[3],small=r[4],
                rejected=r[5],checked=r[6],probed=r[7],treesPerImage=r[-1])
best=winners()
shortlist=[]
for budget in [10**9,150000,100000,70000,45000,25000,15000]:
    top=winners(budget)
    if top and top[0] not in shortlist:shortlist.append(top[0])
for select in [lambda p:sum(p[:4])==16 and history[p][-1]<120000,lambda p:sum(p[:4])>=15, lambda p:p[9]==0, lambda p:p[5]==-100]:
    p=next((p for p in best if select(p)),None)
    if p is None:continue
    if p not in shortlist:shortlist.append(p)
report=dict(candidates=len(history),shortlist=[row(p) for p in shortlist],top=[row(p) for p in best[:10]])
(run/'search.json').write_text(json.dumps(report,indent=2)+'\n')
print(report['shortlist'],flush=True)
