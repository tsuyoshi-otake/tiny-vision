"""Fine-tune a copy of four B5 filters and a joint head with NumPy Adam."""
import argparse
import json
from pathlib import Path
import subprocess
import numpy as np
from scipy.special import expit


def quant(x,bits):
    hi=2**(bits-1)-1
    peak=np.maximum(x.max(0)/hi,-x.min(0)/(hi+1))
    code=np.rint(128+16*np.log2(np.maximum(peak,1/256))).clip(0,255).astype('u1')
    scale=np.exp2((code.astype('f')-128)/16)
    q=np.rint(x/scale).clip(-hi-1,hi).astype('i1')
    return q*scale, code, q


def encode(params):
    w,b,v,c=params
    k,sc,q=quant(w,3)
    t,ts,r=quant(v,4)
    a=np.rint(64*b).clip(-128,127).astype('i1')
    u=np.rint(c*np.array([16,48,48,48,48])).clip(-128,127).astype('i1')
    u[1]=0
    bits=(q.T.ravel()[:,None]>>np.arange(3))&1
    n=r.T.ravel().astype('u1')&15
    buf=np.packbits(bits,bitorder='little').tobytes()+sc.tobytes()+a.tobytes()
    buf+=(n[::2]|(n[1::2]<<4)).tobytes()+ts.tobytes()+u.tobytes()
    assert len(buf)==120
    return [k,a.astype('f')/64,t,u/np.array([16,48,48,48,48],'f')],buf


def initial():
    init=json.loads(subprocess.check_output(['node',str(Path(__file__).with_name('init.cjs'))]))
    w,b,v,c=[np.asarray(init[k],'f') for k in ('w','b','head','bias')]
    # Split existing projection weights between each filter and its copy.
    v=np.vstack((v,v[init['keep']]*.5))
    v[init['keep']]*=.5
    c[3]+=2.25*np.log(.37/.50)
    return [w,b,v,c]


def loss(batch,params,wide):
    w,b,v,c=params
    n=len(b)
    x=batch[:,:48]
    a=batch[:,48:64]
    g=batch[:,64:]
    k=np.arange(48)^8
    f=x@np.hstack((w,w[k]))+np.tile(b,2)
    s=expit(f)
    y=f*s
    l=np.column_stack((a[:,:8],y[:,:n]))
    r=np.column_stack((a[:,8:],y[:,n:]))
    flip=np.array([1,-1,1,1,1],'f')
    z=l@v+(r@v)*flip+c
    # Balance small / missed positives against high scoring B negatives.
    t=g[:,0]
    pos=1+.65*g[:,5]+wide*(g[:,6]>.58)+.75*(g[:,7]<75)
    weight=1+(pos-1)*t
    err=z[:,1:]-np.clip(g[:,1:5],-2.5,2.5)
    rho=np.sqrt(.16+err*err)
    reg_weight=(.8*pos*t)[:,None]*np.array([1,1,.65,.85],'f')
    value=np.sum(weight*(np.logaddexp(0,z[:,0])-t*z[:,0]))+np.sum(reg_weight*(rho-.4))
    delta=np.column_stack((weight*(expit(z[:,0])-t),reg_weight*err/rho))/len(z)
    gv=l.T@delta+r.T@(delta*flip)
    gc=delta.sum(0)
    gc[1]=0
    d=np.column_stack((delta@v[8:].T,(delta*flip)@v[8:].T))*(s+y*(1-s))
    gw=x.T@d
    gb=d.sum(0)
    return value/len(z),[gw[:,:n]+gw[k,n:],gb[:n]+gb[n:],gv,gc]


def train(data,wide,epochs):
    rng=np.random.default_rng(2701)
    p=initial()
    m=[np.zeros_like(x) for x in p]
    v=[np.zeros_like(x) for x in p]
    step=0
    for epoch in range(epochs):
        ids=rng.permutation(len(data))
        total=0.
        # Use a straight-through gradient for the quantized forward pass.
        for start in range(0,len(ids),4096):
            sample=data[ids[start:start+4096]]
            if epoch<epochs//3:
                actual=p
            else:
                actual=encode(p)[0]
            val,grads=loss(sample,actual,wide)
            total+=val*len(sample)
            step+=1
            for j,(u,g) in enumerate(zip(p,grads)):
                m[j]=.9*m[j]+.1*g
                v[j]=.999*v[j]+.001*g*g
                rate=(.004 if j in (0,2) else .009)*(.08+.92*(1-epoch/epochs))
                u-=rate*((m[j]/(1-.9**step))/(np.sqrt(v[j]/(1-.999**step))+1e-7)+.001*u)
                if j==1:np.clip(u,-1.95,1.95,out=u)
        print(epoch+1,round(float(total/len(data)),6),flush=True)
    return encode(p)[1]


if __name__=='__main__':
    opt=argparse.ArgumentParser(description=__doc__)
    opt.add_argument('samples',type=Path)
    opt.add_argument('out',type=Path)
    opt.add_argument('--wide',type=float,default=1.5)
    opt.add_argument('--epochs',type=int,default=16)
    args=opt.parse_args()
    rows=np.fromfile(args.samples,dtype='<f4').reshape(-1,72)
    args.out.write_bytes(train(rows,args.wide,args.epochs))
