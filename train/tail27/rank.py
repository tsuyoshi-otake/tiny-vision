"""Fit a 60-byte verifier for independent B5 predictions on calibration only."""
from pathlib import Path
import argparse
import json
import hashlib
import struct
import sys
import numpy as np
from scipy.optimize import minimize
from scipy.special import expit

sys.path.insert(0,str(Path(__file__).resolve().parent.parent/'wide26'))
from head import hits

DIM=52


def ious(a,b):
    if not len(b):return np.zeros((len(a),0))
    b=np.array(b,float)
    start=np.maximum(a[:,None,:2],b[None,:,:2])
    end=np.minimum(a[:,None,:2]+a[:,None,2:],b[None,:,:2]+b[None,:,2:4])
    area=np.maximum(0,end-start).prod(2)
    return area/(a[:,None,2]*a[:,None,3]+b[None,:,2]*b[None,:,3]-area)


def samples(f,rows,digest):
    for row in rows:
        meta=json.loads(f.readline())
        assert meta['id']==row['id'] and meta['hash']==digest
        base=[dict(zip(['x','y','w','h','score'],b)) for b in meta['base']]
        z=np.array(meta['side'],float).reshape(-1,4)
        if not len(z):continue
        a=np.frombuffer(f.read(len(z)*4*DIM),'<f4').reshape(-1,DIM)
        def boxes(items):return [[b[k] for k in 'xywh'] for b in items]
        seen=hits(row,sorted(base,key=lambda b:-b['score']))
        free=[b for i,b in enumerate(row['gt']) if i not in seen]
        g=ious(z,boxes(free)).max(1,initial=0)
        ignore=ious(z,boxes(row['ignore'])).max(1,initial=0)
        best=ious(z,meta['base']).max(1,initial=0)
        mask=(best<.4)&((ignore<.5)|(g>=.5))
        y=(g>=.5).astype(float)
        # The mining protocol includes photos of difficult non-upright poses.
        # Keep those images, with lower weight than the standing cohort.
        w=np.full(len(y),.4 if row['gt'] and not any(b['standing'] for b in row['gt']) else 1.)
        yield a[mask],y[mask],w[mask]
    assert not f.read()


def train(x,y,weights,pairs=None):
    mu=x.mean(0)
    std=np.maximum(x.std(0),.05)
    a=np.ascontiguousarray((x-mu)/std)
    # Optional pairwise logistic loss on difficult negatives from the same image.
    if pairs is not None:
        pos,neg,strength=pairs
        diff=a[pos]-a[neg]
    def loss(theta):
        pred=a@theta[:-1]+theta[-1]
        value=weights@(np.logaddexp(0,pred)-pred*y)+5*(theta[:-1]@theta[:-1])
        grad=weights*(expit(pred)-y)
        dw=a.T@grad+10*theta[:-1]
        if pairs is not None:
            gap=diff@theta[:-1]
            value+=strength*np.logaddexp(0,-gap).sum()
            dw-=strength*(diff.T@expit(-gap))
        return value,np.r_[dw,grad.sum()]
    r=minimize(loss,np.r_[np.zeros(DIM),-4.],jac=True,method='L-BFGS-B',
               options={'ftol':1e-11,'maxiter':400})
    if not r.success:raise ValueError(r.message)
    coeff=r.x[:-1]/std
    codes=[]
    scales=[]
    deq=[]
    for j in range(0,DIM,13):
        part=coeff[j:j+13]
        byte=int(np.clip(np.ceil(128+12*np.log2(max(1e-6,max(abs(part))/127))),0,255))
        scale=2**((byte-128)/12)
        q=np.rint(part/scale).clip(-127,127).astype('i1')
        scales.append(byte)
        codes.extend(q)
        deq.extend(scale*q.astype(float))
    b=r.x[-1]-np.array(deq)@mu
    return np.asarray(codes,'i1').tobytes()+bytes(scales)+struct.pack('<f',b)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    for k in ['manifest','cache','model','out']:p.add_argument(k,type=Path)
    args=p.parse_args()
    rows=json.loads(args.manifest.read_text())
    assert len(rows)==1366 and sum(len(r['gt']) for r in rows)==4874
    with args.cache.open('rb') as f:
        data=list(samples(f,rows,hashlib.sha256(args.model.read_bytes()).hexdigest()))
    x,y,w=[np.concatenate(group).astype(float) for group in zip(*data)]
    payload=train(x,y,w)
    assert len(payload)==60
    args.out.write_bytes(payload)
    print('candidates',len(y),'positives',int(y.sum()),'bytes',len(payload))
