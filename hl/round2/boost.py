"""Fit integer decision trees and cache development leaf responses for search."""
import argparse, ctypes as C, hashlib, json, time
from decimal import Decimal
from pathlib import Path
import numpy as np

# Size changes are thirty-seconds of the proposal width (each side) and height.
SHAPES=[(-3,0),(2,0),(6,5),(3,10)]
def transform(meta,kind):
    x,y,w,h=meta[:,:4].T
    width=meta[:,6]
    k,r=SHAPES[kind]
    dx=w*k>>5
    return np.stack([np.maximum(0,x-dx),y,np.minimum(width,x+w+dx)-np.maximum(0,x-dx),h-(h*r>>5)],1)

def overlap(labels,counts,meta):
    # Exact IoU thresholding in thousandths, with hundredths-of-a-pixel GT.
    best=np.zeros((len(meta),len(SHAPES)),np.int32)
    for k in range(len(SHAPES)):
        geom=transform(meta,k).astype(np.int64)*100
        start=0
        for g,n in zip(labels,counts,strict=True):
            x,y,w,h=geom[start:start+n].T
            for row in g['gt']:
                u,v,r,s=(round(c*100) for c in row[:4])
                z=np.maximum(0,np.minimum(x+w,u+r)-np.maximum(x,u))*np.maximum(0,np.minimum(y+h,v+s)-np.maximum(y,v))
                q=1000*z//(w*h+r*s-z)
                best[start:start+n,k]=np.maximum(best[start:start+n,k],q)
            start+=n
    return best

def read(run,name):
    raw=np.memmap(run/(name+'.patch'),dtype='u1',mode='r').reshape(-1,2096)
    counts=np.load(run/(name+'.npy'))
    assert len(raw)==counts.sum()
    return raw,raw[:,:48].view('<i4').copy(),counts

def main():
    p=argparse.ArgumentParser()
    p.add_argument('training',type=Path)
    p.add_argument('run',type=Path)
    p.add_argument('ids',type=int,nargs='*')
    args=p.parse_args()
    run=args.run
    buf=(args.training/'labels.json').read_bytes()
    assert hashlib.sha256(buf).hexdigest()=='ecd0dadda9a6a22f314706c2ca32345c0b29b3569e0be600bc62a08177231076'
    rows=json.loads(buf,parse_float=Decimal)
    labels=[g for i,g in enumerate(rows) if i%10]
    train,meta,n=read(run,'train')
    dev,_,_=read(run,'dev')
    quality=overlap(labels,n,meta)
    np.save(run/'quality.npy',quality)
    print('best matches by shape',(quality>=500).sum(axis=0),flush=True)
    lib=C.CDLL(str(run.resolve()/'learn.so'))
    P,I=C.c_void_p,C.c_int
    lib.learn.argtypes=[P,P,P,I,P,I,I,I,I,I,I,C.c_uint,P]
    lib.learn.restype=None
    lib.predict.argtypes=[P,I,P,I,P]
    lib.predict.restype=None
    # label variants, steps, regularization, gain, feature pool, features per level.
    grid=[(0,7,10000,1,4096,640),(1,7,16000,1,8192,768),
          (2,9,8000,1,6144,1024),(0,10,6000,2,6144,768),
          (1,8,6000,0,4096,768),(3,8,10000,1,4096,768),
          (4,12,4000,0,8192,1024),(5,13,3000,0,4096,512),
          (4,8,3000,1,4096,640),(5,8,5000,1,4096,768)]
    (run/'boost_grid.json').write_text(json.dumps(grid)+'\n')
    for j in args.ids or range(len(grid)):
        typ,step,reg,gain,f,tests=grid[j]
        q=quality.max(axis=1) if typ==1 else quality[:,0:2].max(axis=1) if typ==2 else quality[:,1]
        y=q>=540
        if typ==3:
            y=q>=600
        # All strong positives, plus a deterministic sample of hard and typical negatives.
        rng=np.random.default_rng(4703+j)
        neg=np.where((q<370)&(quality.max(axis=1)<485))[0]
        take=np.union1d(neg[np.argsort(-meta[neg,4],kind='stable')[:10000]],
                        rng.choice(neg,22000,replace=False))
        pos=np.where(y)[0]
        if typ>=4:
            # Cap the contribution from repeated proposals around the same large subjects.
            sample=[]
            base=0
            for length in n:
                ids=np.where(y[base:base+length])[0]+base
                sample.extend(rng.choice(ids,min(len(ids),8),replace=False))
                base+=length
            pos=np.array(sample,np.int32)
            if typ==5:pos=np.concatenate([pos,pos[meta[pos,3]<110]])
        indices=np.sort(np.concatenate([pos,take])).astype(np.int32)
        target=y[indices].astype(np.int32)
        seeds=np.r_[np.arange(12),rng.choice(np.arange(12,65536),f-12,replace=False)].astype(np.int32)
        trees=np.zeros((80,13),np.uint8)
        start=time.monotonic()
        print('fit',j,'n',len(target),'positive',target.sum(),flush=True)
        lib.learn(train.ctypes.data,indices.ctypes.data,target.ctypes.data,len(indices),seeds.ctypes.data,
                  len(seeds),len(trees),step,reg,gain,tests,6293+j,trees.ctypes.data)
        np.save(run/f'trees{j}.npy',trees)
        values=np.empty((len(dev),len(trees)),np.int8)
        lib.predict(dev.ctypes.data,len(dev),trees.ctypes.data,len(trees),values.ctypes.data)
        np.save(run/f'leaf{j}.npy',values)
        print('done',j,'seconds',int(time.monotonic()-start),flush=True)

if __name__=='__main__':main()
