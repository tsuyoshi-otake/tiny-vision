"""Train with a private development split. No inputs from the two test sets."""
import argparse, ctypes as C, hashlib, json, time
from concurrent.futures import ThreadPoolExecutor
from decimal import Decimal
from pathlib import Path
import numpy as np
from PIL import Image

p=argparse.ArgumentParser()
p.add_argument('train',type=Path)
p.add_argument('run',type=Path)
p.add_argument('--lib',default='/tmp/hl.so')
p.add_argument('--jobs',type=int,default=7)
p.add_argument('--rounds',type=int,default=2)
p.add_argument('--cost',type=int,default=2500000)
p.add_argument('--ratio',type=int,default=8)
p.add_argument('--epochs',type=int,default=14)
p.add_argument('--resume',type=int,default=0)
args=p.parse_args()
if args.resume<0 or args.resume>args.rounds or min(args.cost,args.ratio,args.epochs,args.jobs)<=0:
    p.error("check optimizer and resume settings")
run=args.run
run.mkdir(exist_ok=True,parents=True)
lib=C.CDLL(args.lib)
I=C.c_int
P=C.c_void_p
lib.extract.argtypes=[P,I,I,P,I,I,I,I,I,I,P,P,I,I]
lib.fit.argtypes=[P,P,I,I,I,I,I,P]
lib.fit.restype=None
labels=(args.train/'labels.json').read_bytes()
assert hashlib.sha256(labels).hexdigest()=='ecd0dadda9a6a22f314706c2ca32345c0b29b3569e0be600bc62a08177231076'
images=json.loads(labels,parse_float=Decimal)
dev=images[::10]
train=[x for i,x in enumerate(images) if i%10!=0]
bw,bh,rows=5,12,16
d=128*rows
pool=ThreadPoolExecutor(args.jobs)

def extract(img,mode,weight,arg):
    with Image.open(args.train/'data'/f"{img['id']:012d}.jpg") as im:
        data=np.asarray(im.convert('RGBA'))
        width,height=im.size
    assert width==img['width'] and height==img['height'] and max(width,height)<=640
    g=img['gt']+img['ignore']
    gt=np.array([[round(c*100) for c in b]+[0] for b in g],np.int32)
    n=len(img['gt'])
    out=np.empty((4096,5),np.int32) if mode==2 else np.empty((n*2+36,d),np.uint8)
    r=lib.extract(data.ctypes.data,width,height,gt.ctypes.data,n,len(g),mode,bw,bh,rows,
                  weight.ctypes.data if weight is not None else None,out.ctypes.data,arg,img['id'])
    if mode==2:return out[:r].copy()
    return out[:r&65535].copy(),r>>16

def features(weight,iteration):
    patches=list(pool.map(lambda i:extract(i,int(iteration>0),weight,8 if iteration else 24),train))
    y=np.concatenate([np.where(np.arange(len(x))<n,1,-1).astype(np.int32) for x,n in patches])
    x=np.concatenate([x for x,n in patches])
    return x,y

def learn(x,y):
    model=np.zeros(d+1,np.int32)
    lib.fit(x.ctypes.data,y.ctypes.data,len(y),rows,args.epochs,args.cost,args.ratio,model.ctypes.data)
    # Enforce exact reflection symmetry before requantization.
    w=model[:-1].reshape(-1,8,16).astype(np.int64)
    w=w+w[:,::-1,np.r_[(-np.arange(8))%8,8:16]]
    scale=max(1,(int(abs(w).max())+126)//127)
    q=((w+scale//2)//scale).astype(np.int8).flatten()
    return q,(int(model[-1])*1024)//scale,2*(1<<32)//scale

def report(*a):
    print(int(time.monotonic()-start),'s',*a,flush=True)

start=time.monotonic()
xall=[]
yall=[]
w=None
for k in range(args.rounds+1):
    sample=run/f'samples{k}.npz'
    if k<args.resume:
        s=np.load(sample)
        x,y=s['x'],s['y']
        w=np.fromfile(run/f'w{k}',np.int8)
    else:
        x,y=features(w,k)
        np.savez(sample,x=x,y=y)
    xall.append(x[y<0])
    yall.append(y[y<0])
    report('round',k,'patches',len(y),'positive',sum(y>0))
    if k<args.resume:continue
    w,bias,margin=learn(np.concatenate(xall+[x[y>0]]),np.concatenate(yall+[y[y>0]]))
    w.tofile(run/f'w{k}')
    report('bias',bias,'margin',margin,'max',max(w))
    floor=-bias-2*margin
    preds=list(pool.map(lambda i:extract(i,2,w,floor),dev))
    np.savez(run/f'dev{k}.npz',*preds)
    report('dev candidates',sum(map(len,preds)))
pool.shutdown()
