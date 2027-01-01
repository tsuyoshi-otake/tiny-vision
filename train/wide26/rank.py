"""Train the final scorer only on the calibration images. No evaluation inputs.
python -B rank.py cal.json cal-feat head74.bin rank.bin [--regularization 10] [--power .5]
"""
import argparse
import hashlib
import json
from pathlib import Path
import struct
import numpy as np
from scipy.optimize import minimize
from scipy.special import expit

DIM=115

def overlap(a,b):
    if not len(b):return np.zeros((len(a),0))
    b=np.asarray(b,dtype=float)
    xy=np.maximum(a[:,None,:2],b[None,:,:2])
    wh=np.minimum(a[:,None,:2]+a[:,None,2:4],b[None,:,:2]+b[None,:,2:4])-xy
    area=np.maximum(0,wh).prod(2)
    return area/(a[:,None,2]*a[:,None,3]+b[None,:,2]*b[None,:,3]-area)

def read(row,path,head_hash,power,quality,mask,residual,focus):
    with path.open('rb') as f:
        info=json.loads(f.readline())
        x=np.frombuffer(f.read(),'<f4').reshape(-1,DIM)
    assert info['id']==row['id'] and info['hash']==head_hash
    assert info['mask']==mask,'Rebuild the cache for the selected streams'
    rects=np.array(info['boxes'],dtype=float).reshape(-1,6)
    assert len(rects)==len(x)
    if not len(x):return None
    def boxes(key):
        return [[b[k] for k in 'xywh'] for b in row[key]]
    match=overlap(rects,boxes('gt'))
    standard=(rects[:,5]==0)&(rects[:,4]>=.7)
    if residual:
        # Charge alternate proposals for double counting a person who is
        # already detected. Keep the original labels for the primary branch.
        baseline=np.flatnonzero(standard)
        available=np.ones(match.shape[1],dtype=bool)
        for i in baseline[np.argsort(-rects[baseline,4],kind='stable')]:
            valid=np.flatnonzero(available&(match[i]>=.5))
            if len(valid):
                chosen=max(valid,key=lambda k:(match[i,k],k))
                available[chosen]=False
            else:
                match[i]=0
        match[np.ix_(~standard,~available)]=0
    max_iou=match.max(1,initial=0)
    good=max_iou>=.50
    ignore=(overlap(rects,boxes('ignore')).max(1,initial=0)>=.5)&~good
    # Correlated copies of a strong detection should not dominate the loss.
    support=(overlap(rects,rects)>=.5).sum(1)
    w=np.maximum(1,support)**(-power)
    if residual:
        w[standard]=1
        # Most duplicates of the main detections are suppressed in inference.
        duplicate=overlap(rects,rects[standard].tolist()).max(1,initial=0)>.45
        w[duplicate&~standard]*=.1
    # Balance photos containing a standing person against other poses.
    if row['gt'] and not any(b['standing'] for b in row['gt']): w*=.5
    if focus:
        # Base first: use disjoint proposals at the second stage. Reduce the
        # influence of low confidence raw peaks during final calibration.
        overlap_base=overlap(rects,rects[standard].tolist()).max(1,initial=0)
        w[~standard&(overlap_base>.35)]=0
        w[~standard&(rects[:,5]>=5)]*=.25
        w[standard]*=3
        if row['gt'] and not any(b['standing'] for b in row['gt']): w*=.25
    y=(1-quality)*good+quality*np.clip((max_iou-.35)/.3,0,1)
    return x[~ignore],y[~ignore],w[~ignore]

def fit(x,y,w,regularization):
    mean=x.mean(0)
    std=np.maximum(x.std(0),.05)
    z=np.ascontiguousarray((x-mean)/std)
    def loss(theta):
        pred=z@theta[:-1]+theta[-1]
        v=w@(np.logaddexp(0,pred)-pred*y)
        grad=w*(expit(pred)-y)
        a=theta[:-1]
        return v+.5*regularization*(a@a),np.r_[z.T@grad+regularization*a,grad.sum()]
    v=np.zeros(DIM+1)
    v[-1]=-2
    r=minimize(loss,v,jac=True,method='L-BFGS-B',options={'maxiter':350,'ftol':1e-10})
    if not r.success:raise ValueError(r.message)
    a=r.x[:-1]/std
    return a,r.x[-1]-a@mean

def quantize(coef,intercept,x):
    # Eight blocks of signed int8 weights. The last block has ten entries.
    codes,steps,values=[],[],[]
    for start in range(0,DIM,15):
        w=coef[start:start+15]
        byte=int(np.clip(np.ceil(128+12*np.log2(max(1e-6,np.max(abs(w))/127))),0,255))
        scale=2**((byte-128)/12)
        q=np.rint(w/scale).clip(-127,127).astype('i1')
        steps.append(byte)
        codes.extend(q)
        values.extend(scale*q.astype(float))
    # Undo the mean score shift caused by rounding.
    b=intercept+(coef-np.asarray(values))@x.mean(axis=0)
    return np.asarray(codes,'i1').tobytes()+bytes(steps)+struct.pack('<f',b)

def load_data(rows,folder,head,power,quality,mask,residual,focus):
    h=hashlib.sha256(head.read_bytes()).hexdigest()
    arrays=[read(r,folder/(str(r['id'])+'.bin'),h,power,quality,mask,residual,focus) for r in rows]
    return [np.concatenate(v).astype(float) for v in zip(*(r for r in arrays if r is not None))]

if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('manifest',type=Path)
    p.add_argument('folder',type=Path)
    p.add_argument('head',type=Path)
    p.add_argument('out',type=Path)
    p.add_argument('--regularization',type=float,default=10.)
    p.add_argument('--power',type=float,default=.5)
    p.add_argument('--residual',action='store_true')
    p.add_argument('--focus',action='store_true')
    p.add_argument('--mask',type=int,default=127)
    p.add_argument('--quality',type=float,default=0.)
    args=p.parse_args()
    rows=json.loads(args.manifest.read_text())
    x,y,w=load_data(rows,args.folder,args.head,args.power,args.quality,args.mask,args.residual,args.focus)
    a,b=fit(x,y,w,args.regularization)
    payload=quantize(a,b,x)
    assert len(payload)==127
    args.out.write_bytes(payload)
    print('images, proposals, positive mass, packed bytes',len(rows),len(x),round(y.sum(),3),len(payload))
