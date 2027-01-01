"""Select a consensus rule and final threshold using only train2017 development."""
import sys,hashlib,json,ctypes as C,itertools
from pathlib import Path
from decimal import Decimal
import numpy as np
root,run=map(Path,sys.argv[1:3])
buf=(root/'labels.json').read_bytes()
assert hashlib.sha256(buf).hexdigest()=='ecd0dadda9a6a22f314706c2ca32345c0b29b3569e0be600bc62a08177231076'
dev=json.loads(buf,parse_float=Decimal)[::10]
gt=np.array([[round(c*100) for c in b] for g in dev for b in g['gt']+g['ignore']],np.int32)
ng=np.array([[len(g['gt']),len(g['ignore'])] for g in dev],np.int32)
assert ng[:,0].max()<=256 and len(dev)==180
lib=C.CDLL(str(run.resolve()/'calibrate.so'))
I,P=C.c_int,C.c_void_p
lib.evaluate.argtypes=[I,P,P,I,P,P,P,P]
lib.evaluate.restype=None
def ptr(a):return a.ctypes.data
opts=np.array(list(itertools.product([35,45,55,65,75],[-2000,0,1000,2500,5000,8000],
    [0,3,6,8],[24,28,32,36,40,44,48])),np.int32)
trials=[]
for row in json.load(open(run/'finalists.json')):
    raw=np.fromfile(run/f"raw-{row['index']}"/'boxes',dtype=np.int32)
    boxes=[];counts=[]
    i=0
    for g in dev:
        n=int(raw[i])
        assert 0<=n<=256
        counts.append(n)
        boxes.append(raw[i+1:i+1+5*n])
        i+=1+5*n
    assert i==len(raw)
    counts=np.array(counts,np.int32)
    boxes=np.concatenate(boxes)
    values=np.zeros((len(opts),4),np.int32)
    lib.evaluate(len(opts),ptr(opts),ptr(values),len(dev),ptr(boxes),ptr(counts),ptr(gt),ptr(ng))
    best=int(values[:,0].argmax())
    f,cut,tp,fp=map(int,values[best])
    agree,bonus,weight,nms=map(int,opts[best])
    cfg=dict(row['config'],NMS=nms,CUTOFF=-85000,AGREE=agree,BONUS=bonus,BLEND=weight,FINAL=cut)
    trials.append(dict(index=row['index'],cfg=cfg,f1ppm=f,tp=tp,fp=fp,baseline=row['f1ppm']))
    print(row['index'],f,cut,tp,fp,agree,bonus,weight,nms,flush=True)
best=max(trials,key=lambda r:r['f1ppm'])
(run/'consensus.json').write_text(json.dumps(dict(evaluated=len(opts)*len(trials),trials=trials),indent=2)+'\n')
(run/'winner.json').write_text(json.dumps(best['cfg'],indent=2)+'\n')
