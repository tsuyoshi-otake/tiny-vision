"""Refit the first-stage integer SVM on mined samples. Test on development only."""
import argparse, ctypes as C, hashlib, json, sys
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor
import numpy as np
from PIL import Image
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from dev import evaluate

ap=argparse.ArgumentParser()
ap.add_argument("training",type=Path)
ap.add_argument("mined",type=Path)
ap.add_argument("out",type=Path)
ap.add_argument("lib")
ap.add_argument("--jobs",type=int,default=6)
args=ap.parse_args()
d=args.out
d.mkdir(exist_ok=True,parents=True)
I,P=C.c_int,C.c_void_p
lib=C.CDLL(args.lib)
lib.extract.argtypes=[P,I,I,P,I,I,I,I,I,I,P,P,I,I]
lib.fit.argtypes=[P,P,I,I,I,I,I,P]
lib.fit.restype=None
labels=(args.training/'labels.json').read_bytes()
assert hashlib.sha256(labels).hexdigest()=='ecd0dadda9a6a22f314706c2ca32345c0b29b3569e0be600bc62a08177231076'
dev=json.loads(labels)[::10]
with ThreadPoolExecutor(args.jobs) as pool:
    def load(g):
        with Image.open(args.training/'data'/f"{g['id']:012d}.jpg") as im:
            return np.asarray(im.convert("RGBA"))
    frames=list(pool.map(load,dev))
    def eval_one(a):
        h,w=a.shape[:2]
        dest=np.empty((4096,5),np.int32)
        n=lib.extract(a.ctypes.data,w,h,None,0,0,2,5,12,16,q.ctypes.data,dest.ctypes.data,-100000000,0)
        dest=dest[:n]
        x,y,bw,bh,s=dest.T
        s[:]=s*unit+140*bh-20000*abs(2*y+bh-h)//h
        return dest[np.argsort(-s,kind='stable')[:64]]
    samples=[]
    for i in range(3):
        with np.load(args.mined/f'samples{i}.npz') as r:
            x,y=r['x'],r['y']
            samples.append(x[y<0])
    samples.append(x[y>0])
    X=np.concatenate(samples)
    Y=np.full(len(X),-1,np.int32)
    Y[-len(samples[-1]):]=1
    del samples
    report=[]
    # Parameter grid deliberately includes different class penalties and precisions.
    for cost,ratio,epochs in [(2500000,8,14),(900000,16,18),(5600000,12,16),(12000000,16,14),(2200000,28,18)]:
        model=np.zeros(2049,np.int32)
        lib.fit(X.ctypes.data,Y.ctypes.data,len(Y),16,epochs,cost,ratio,model.ctypes.data)
        W=model[:-1].reshape(16,8,16).astype(np.int64)
        W=W+W[:,::-1,np.r_[(-np.arange(8))%8,8:16]]
        for bits in [6,8]:
            peak=(1<<(bits-1))-1
            unit=1<<(8-bits)
            scale=(int(abs(W).max())+peak-1)//peak
            q=((W+scale//2)//scale).astype(np.int8).flatten()
            path='front'+str(len(report))
            q.tofile(d/path)
            r=list(pool.map(eval_one,frames))
            result=evaluate(dev,r,40,32)
            print(path,cost,ratio,bits,result,flush=True)
            report.append(dict(name=path,cost=cost,ratio=ratio,epochs=epochs,bits=bits,
                               devF1Percent=result[0],cut=result[1],tp=result[2],fp=result[3]))
            (d/'front.json').write_text(json.dumps(report,indent=2)+'\n')
