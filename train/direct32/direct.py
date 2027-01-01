"""Direct spatial filters at each stage, with a differentiable ASCII selection."""
from pathlib import Path
import sys
import numpy as np
from scipy.special import expit, softmax

sys.path.insert(0, str(Path(__file__).resolve().parents[1]/'full30'))
from network import TABLE
REVERSE = [np.array([0,7,6,5,4,3,2,1,8,9,10,11,12,13,14])] + [
    np.r_[np.arange(16)^8, np.arange(16,20)^2]]*4
SHAPES = [(3,3,15,2)] + [(3,3,20,2)]*3 + [(3,1,20,4)]
SIGN = np.array([1,-1,1,1,1], 'f')
DEN = np.array([32,64], 'f')


def reflect(w, i):
    return w[:,::-1,REVERSE[i],:]


def expand(vectors, gains, bias, head, offset):
    layers=[]
    a=b=0
    for i,shape in enumerate(SHAPES):
        n=int(np.prod(shape))
        half=vectors.ravel()[a:a+n].reshape(shape)*gains[i]
        k=np.concatenate((half,reflect(half,i)),axis=-1)
        layers.append((k,np.tile(bias[b:b+shape[-1]],2)))
        a+=n
        b+=shape[-1]
    assert (a,b)==(1590,12)
    c=np.zeros(5, dtype=offset.dtype)
    c[[0,3]]=offset
    return layers,np.vstack((head,head*SIGN)),c


def nibbles(code):
    x=code.astype('u1').ravel()&15
    return (x[::2]+16*x[1::2]).tobytes()


def materialize(params, temp, hard=True):
    logits, loggain, b, head, c=params
    p=softmax(logits/temp,axis=1)
    if not hard:
        return expand(p@TABLE,np.exp(loggain),b,head,c),p,None
    ids=logits.argmax(1)
    gain=np.rint(128+16*loggain/np.log(2)).clip(0,255).astype('u1')
    bias=np.rint(b*8).clip(-8,7).astype('i1')
    peak=np.maximum(head.max(0)/7,-head.min(0)/8)
    scale=np.rint(128+16*np.log2(peak.clip(min=1/256))).clip(0,255).astype('u1')
    s=np.exp2((scale.astype('f')-128)/16)
    q=np.rint(head/s).clip(-8,7).astype('i1')
    off=np.rint(c*DEN).clip(-128,127).astype('i1')
    blob=bytes((ids+32).astype('u1'))+gain.tobytes()+nibbles(bias)+nibbles(q.T)+scale.tobytes()+off.tobytes()
    assert len(blob)==187
    g=np.exp2((gain.astype('f')-128)/16)
    return expand(TABLE[ids],g,bias.astype('f')/8,q*s,off/DEN),p,blob


def patches(x,kw,d):
    n,h,w,c=x.shape
    u,y,z,t=x.strides
    # Rows of the im2col matrix correspond to valid output cells.
    dims=(n,h-2*d,w+1-kw,3,kw,c)
    a=np.lib.stride_tricks.as_strided(x,shape=dims,strides=(u,y,z,d*y,z,t),writeable=False)
    return np.ascontiguousarray(a).reshape(-1,3*kw*c)


def forward(xs,net):
    layers,head,offset=net
    tape=[]
    for i,(k,bias) in enumerate(layers):
        x=xs[0][:,:,:,:15] if i==0 else np.concatenate((xs[i],y),axis=3)
        n,h,w,c=x.shape
        kw=k.shape[1]
        step=1+(i>=3)
        cols=patches(x,kw,step)
        pre=(cols@k.reshape(-1,len(bias))+bias).reshape(n,h-2*step,w+1-kw,-1)
        s=expit(pre)
        y=pre*s
        tape.append((cols,s,y))
    return xs[5]+y.reshape(len(y),8)@head+offset,tape


def backward(delta,tape,net,prob,loggain,temp):
    layers,head,_=net
    grad_head=tape[-1][2].reshape(-1,8).T@delta
    grad_head=grad_head[:4]+grad_head[4:]*SIGN
    grad_offset=delta.sum(0)[[0,3]]
    dy=(delta@head.T)[:,None,None,:]
    dv,db,ds=[],[],[]
    for i in range(4,-1,-1):
        k,bias=layers[i]
        cols,s,y=tape[i]
        n,h,w,o=y.shape
        dz=(dy*(s+y*(1-s))).reshape(-1,o)
        dw=(cols.T@dz).reshape(k.shape)
        db.append(dz.sum(0).reshape(2,-1).sum(0))
        ds.append(np.sum(dw*k))
        half=dw[:,:,:,:o//2]+reflect(dw[:,:,:,o//2:],i)
        dv.append((half*np.exp(loggain[i])).ravel())
        if i:
            # Old B channels are immutable. Only the last four inputs
            # require a gradient at the preceding layer.
            kw=k.shape[1]
            d=1+(i>=3)
            back=(dz@k[:,:,16:,:].reshape(-1,o).T).reshape(n,h,w,3,kw,4)
            dy=np.zeros((n,h+2*d,w+kw-1,4),dtype=dz.dtype)
            for a in range(3):
                for b in range(kw):
                    dy[:,a*d:a*d+h,b:b+w]+=back[:,:,:,a,b]
    g=np.concatenate(dv[::-1]).reshape(159,10)@TABLE.T
    dl=prob*(g-(prob*g).sum(1,keepdims=True))/temp
    return [dl,np.asarray(ds[::-1]),np.concatenate(db[::-1]),grad_head,grad_offset]


def objective(z,t,teacher,strength,wide):
    y=t[:,0]
    w=1+wide*(t[:,5]>.60)+.5*((y>0)&(t[:,6]<75))
    w=np.where(y>0,w,.35+1.75*t[:,7]).astype(z.dtype)
    logits=2*(z[:,0]+1.1)
    loc=z[:,1:]-t[:,1:5].clip(-2.4,2.4)
    rho=np.sqrt(loc*loc+.16)
    reg=(w*y)[:,None]*np.array([.7,.7,.8,.8],'f')
    delta=z-teacher
    cost=np.sum(w*(np.logaddexp(0,logits)-y*logits))+np.sum(reg*(rho-.4))
    cost+=.5*strength*np.sum(delta**2)
    grad=np.column_stack((2*w*(expit(logits)-y),reg*loc/rho))
    return cost/len(y),(grad+strength*delta)/len(y)
