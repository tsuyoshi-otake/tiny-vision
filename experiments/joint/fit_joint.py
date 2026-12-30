"""Train a v7-compatible 240/360-byte PatchHead on CPU, using cached .feat/.vec.
The hidden neurons and one patch projection are optimized jointly.
The three affine parameters for each row are stored as little-endian FP16.
"""
import argparse
import os
from pathlib import Path
for key in ('OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','OMP_NUM_THREADS'):
    os.environ[key]='1'
import numpy as np
from scipy.special import expit

def batches(args):
    """Mix sources inside a shard. Release all vectors before reading the next."""
    for j in range(3):
        pieces=[]
        for key in args.keys.split(','):
            path=args.root/f'{key}-{j}'
            a=np.memmap(str(path)+'.feat','<f4','r').reshape(-1,120)
            v=np.memmap(str(path)+'.vec','<f4','r').reshape(-1,224)
            if len(a)!=len(v):
                raise ValueError(f'partial or mismatched cache for {path}')
            keep=(a[:,3]<.5)|(a[:,2]>=.5)
            weight=args.negative if key=='neg6' else 1.
            pieces.append((np.c_[a[keep,8:116],v[keep]],a[keep,2],np.full(keep.sum(),weight,'f')))
            del a,v
        data=[np.concatenate(x) for x in zip(*pieces)]
        del pieces
        yield data
        del data

def statistics(args):
    sx=np.zeros(332)
    c=np.zeros((332,332))
    n=positives=0
    for x,overlap,_ in batches(args):
        sx+=x.sum(0,dtype='d')
        c+=x.T@x
        n+=len(x)
        positives+=int(np.sum(overlap>=.5))
        del x
    print('Training proposals',n,'of which positive',positives)
    mu=sx/n
    H=c/n-np.outer(mu,mu)+np.eye(332)*.002
    return mu.astype('f'),np.sqrt(np.maximum(.04,np.diag(H))).astype('f'),H

def pack(w,b,v,mu,H):
    """Minimize activation error under the empirical covariance of a branch."""
    best=np.inf
    for step in np.linspace(.51,1.16,10)*max(abs(w))/7:
        a=w/step
        q=np.rint(a).clip(-8,7)
        for _ in range(5):
            for i in range(len(q)):
                q[i]=min(7,max(-8,round(q[i]+H[i]@(a-q)/H[i,i])))
        loss=(w-step*q)@H@(w-step*q)
        if loss<best:
            best=loss
            selected=q.astype('i1'),np.float16(step)
    q,s=selected
    buf=((q[::2]&15)|((q[1::2]&15)<<4)).astype('u1').tobytes()
    return buf+np.array([s,b-mu@(q.astype('f')*s),v],'<f2').tobytes()

def train(args):
    mu,sd,H=statistics(args)
    rng=np.random.default_rng(args.seed)
    W=rng.normal(size=(108,args.units)).astype('f')*.028
    B=np.zeros(args.units,'f')
    V=np.array([-1.25,1.25,-1.25,1.25],'f')[:args.units]
    U=rng.normal(size=(224,1)).astype('f')*.012
    bias=np.array([-2.],'f')
    params=[W,B,V,U,bias]
    mom=[np.zeros_like(p) for p in params]
    sq=[v.copy() for v in mom]
    step=0
    for epoch in range(args.epochs):
        for x,overlap,weight in batches(args):
            x-=mu
            x/=sd
            y=(overlap>=.5).astype('f')
            order=rng.permutation(len(x))
            for j in range(0,len(x),512):
                i=order[j:j+512]
                a=x[i]
                h=np.tanh(a[:,:108]@W+B)
                z=h@V+(a[:,108:]@U).ravel()+bias
                dl=(expit(z)-y[i])*weight[i]/len(i)
                dh=dl[:,None]*V*(1-h*h)
                grad=[a[:,:108].T@dh+args.reg*W,dh.sum(0),dl@h+.0001*V,
                      a[:,108:].T@dl[:,None]+args.reg*U,dl.sum()]
                step+=1
                lr=.005/(1+epoch/11)
                for p,m,s,g in zip(params,mom,sq,grad):
                    m*=.9
                    m+=.1*g
                    s*=.999
                    s+=.001*g*g
                    p-=lr/(1-.9**step)*m/(np.sqrt(s/(1-.999**step))+1e-7)
            del x
    # Fold standardization into the weights, then compensate the offset
    # using the quantized weights. The patch record stores gain before bias.
    first=b''.join(pack(u/sd[:108],b,v,mu[:108],H[:108,:108]) for u,b,v in zip(W.T,B,V))
    patch=pack(U[:,0]/sd[108:],bias[0],1.,mu[108:],H[108:,108:])
    patch=patch[:-4]+patch[-2:]+patch[-4:-2]
    blob=first+patch+bytes([128+round(100*args.threshold),round(100*args.strength)])
    assert len(blob)==120+60*args.units
    return blob

if __name__=='__main__':
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument('--root',type=Path,required=True)
    cli.add_argument('--out',type=Path,required=True)
    cli.add_argument('--keys',default='train5,crowd,train6,neg6,train7nc')
    cli.add_argument('--units',type=int,choices=[2,4],default=4)
    cli.add_argument('--epochs',type=int,default=20)
    cli.add_argument('--negative',type=float,default=.25)
    cli.add_argument('--reg',type=float,default=.001)
    cli.add_argument('--seed',type=int,default=2026)
    cli.add_argument('--threshold',type=float,default=-.05)
    cli.add_argument('--strength',type=float,default=.4)
    args=cli.parse_args()
    blob=train(args)
    args.out.write_bytes(blob)
    print(args.out,len(blob),'bytes')
