"""Fit the 30-byte side output on frozen B activations. NumPy/SciPy, no GPU.
Usage: python -B head.py fit.json fit-features wide.bin [--ratio 74]
"""
import argparse
import json
from pathlib import Path
import numpy as np
from scipy.optimize import minimize
from scipy.special import expit

def matrix(boxes):
    a=np.array([[b[k] for k in 'xywh'] for b in boxes],float).reshape(-1,4)
    a[:,:2]+=a[:,2:]*.5
    return a

def hits(row,base):
    seen=set()
    for b in base:
        best=.5
        chosen=None
        for i,g in enumerate(row['gt']):
            if i in seen:
                continue
            z=max(0,min(g['x']+g['w'],b['x']+b['w'])-max(g['x'],b['x']))*max(0,min(g['y']+g['h'],b['y']+b['h'])-max(g['y'],b['y']))
            u=z/(g['w']*g['h']+b['w']*b['h']-z)
            if u>=best:
                chosen,best=i,u
        if chosen is not None:
            seen.add(chosen)
    return seen

def targets(row,path,ratio):
    with path.open('rb') as f:
        meta=json.loads(f.readline())
        raw=np.frombuffer(f.read(),'<f4').reshape(-1,17)
    assert meta['id']==row['id']
    if not len(raw):
        return None
    gt=matrix(row['gt'])
    ignored=matrix(row['ignore'])
    seen=hits(row,meta['base'])
    # Match nine closest legal centers per level. As in prep.atss, sample
    # standard deviation and IoU statistics are computed over ALL levels,
    # independently of how many cells were kept for the negative sample.
    levels=meta['levels']
    indices=raw[:,0].astype(int)
    sizes=np.repeat(np.asarray(levels)[:,:3],[v[3] for v in levels],axis=0)
    s=sizes[:,2]
    x=indices%sizes[:,0]+1.5
    y=indices//sizes[:,0]+5.5
    width=12*ratio
    best=np.zeros(len(raw))
    labels=np.zeros((len(raw),5),float)
    weight=np.ones(len(raw))
    pos=[]
    for j,(cx,cy,bw,bh) in enumerate(gt):
        pairs=[]
        all_iou=[]
        start=0
        for W,H,scale,n in levels:
            xx=cx/scale-1.5
            yy=cy/scale-5.5
            ox=min(max(round(xx)-4,0),max(0,W-9))
            oy=min(max(round(yy)-4,0),max(0,H-9))
            u=ox+np.arange(min(W,9))
            v=oy+np.arange(min(H,9))
            dist=(v[:,None]-yy)**2+(u-xx)**2
            order=np.argsort(dist.ravel(),kind='stable')[:9]
            a=u[order%len(u)]
            b=v[order//len(u)]
            dx,dy=np.abs(xx-a),np.abs(yy-b)
            gw,gh=bw/scale,bh/scale
            area=(np.clip((gw+width)*.5-dx,0,min(gw,width))*
                  np.clip((gh+12)*.5-dy,0,min(gh,12)))
            z=area/(width*12+gw*gh-area)
            all_iou.extend(z)
            pairs.append((start,n,b*W+a,z,(dx<gw*.5)&(dy<gh*.5)))
            start+=n
        cutoff=np.mean(all_iou)+np.std(all_iou,ddof=1)
        for start,n,k,z,inside in pairs:
            take=inside&(z>=cutoff)
            if not take.any():
                continue
            r,t=np.where(indices[start:start+n,None]==k[take])
            r+=start
            v=z[take][t]
            sel=best[r]<v
            best[r[sel]]=v[sel]
            pos.append((j,r[sel],v[sel]))
    for j,k,z in pos:
        k=k[z==best[k]]
        if not len(k): continue
        cx,cy,bw,bh=gt[j]
        dx=cx/s[k]-x[k]
        dy=cy/s[k]-y[k]
        dh=np.log(bh/(12*s[k]))
        geom=(dx/1.4)**2+(dy/2)**2+(dh/.35)**2
        labels[k]=np.column_stack((np.exp(-.45*geom),dx,dy/1.5,np.full(len(k),np.log(bw/bh/ratio)*2.25),dh*4))
        # Emphasize missed people, but keep the difficult narrow neighbors
        # as real people, not background. No use of dev or fixed detections.
        weight[k]=(1 if j in seen else 2.0)*(1 if bw/bh<.5 else 2.5)
    valid=(best==0)
    for cx,cy,bw,bh in ignored:
        valid &= ((cx/s-x)/1.4)**2+((cy/s-y)/2)**2+(np.log(bh/(12*s))/.35)**2>=1.6
    # Keep the hardest frozen-B negatives and a uniform coverage sample.
    fg=np.flatnonzero(labels[:,0]>.04)
    bg=np.flatnonzero(valid)
    if len(fg)==0 or len(bg)==0:
        return None
    # The first 60 entries of each block are B's strongest, in rank order.
    rank=np.arange(len(raw))-np.repeat(np.cumsum([0]+[n for *_,n in levels[:-1]]),[n for *_,n in levels])
    hard=bg[rank[bg]<12]
    rest=bg[rank[bg]>=12]
    neg=np.unique(np.r_[hard,rest[::max(1,len(rest)//100)]])
    if not len(hard):
        hard=neg
    rows=np.r_[fg,neg]
    plus=raw[:,1:9]+raw[:,9:]
    minus=raw[:,1:9]-raw[:,9:]
    # A pair compares a strong positive against a high-scoring false cell
    # in the very same image. Sampling is deterministic in ledger order.
    winners=fg[labels[fg,0]>.45]
    pairs=plus[winners]-plus[np.resize(hard,len(winners))]
    return plus[rows],minus[rows],labels[rows],weight[rows],pairs

def minimize_quant(loss,bias_step,dx=False):
    # Optimize in float then minimize the same objective on the deployed
    # signed 4-bit lattice, including exact log2 scale and signed-byte bias.
    size=8 if dx else 9
    float_fit=minimize(lambda a:loss(a,True),np.zeros(size),jac=True,method='L-BFGS-B',
                       options={'maxiter':100,'ftol':1.e-10})
    values=float_fit.x
    mx=max(max(values[:8])/7,-min(values[:8])/8,1/256)
    center=int(np.rint(128+16*np.log2(mx)))
    chosen=None
    for byte in range(max(0,center-6),min(256,center+8),2):
        scale=2**((byte-128)/16)
        step=np.array([scale]*8+([] if dx else [1/bias_step]))
        codes=(values/step).round().astype(int)
        codes[:8]=codes[:8].clip(-8,7)
        if not dx: codes[8]=codes[8].clip(-128,127)
        fit=loss(codes*step,False)
        for _ in range(4):
            moved=False
            for k in range(size):
                for sign in (-1,1):
                    z=codes.copy()
                    z[k]+=sign
                    if not ((-8 if k<8 else -128)<=z[k]<(8 if k<8 else 128)):continue
                    cost=loss(z*step,False)
                    if cost<fit:
                        codes,fit,moved=z,cost,True
            if not moved: break
        if chosen is None or fit<chosen[0]: chosen=fit,codes,byte
    cost,codes,byte=chosen
    print('fit',round(float_fit.fun,5),'int4',round(cost,5),'scale',byte,'codes',list(map(int,codes)),flush=True)
    return codes[:8],byte,0 if dx else codes[-1]

def train(rows,folder,ratio):
    chunks=[]
    for i,r in enumerate(rows):
        chunk=targets(r,folder/(str(r['id'])+'.bin'),ratio)
        if chunk: chunks.append(chunk)
    plus,minus,y,weights,pairs=[np.concatenate(v).astype(float) for v in zip(*chunks)]
    print('images, usable, cells, positives, pairs',len(rows),len(chunks),len(y),sum(y[:,0]>0),len(pairs),flush=True)
    weights[y[:,0]==0]*=.55
    X=np.column_stack((plus,np.ones(len(plus))))
    T=y[:,0]
    W=weights/weights.sum()
    def classify(a,grad):
        s=X@a
        diff=pairs@a[:8]
        loss=W@(np.logaddexp(0,s)-T*s)+.20*np.logaddexp(0,-diff).mean()+.001*(a[:8]@a[:8])
        if not grad:return loss
        g=X.T@(W*(expit(s)-T))
        g[:8]+=.002*a[:8]-.20*(pairs.T@expit(-diff))/len(pairs)
        return loss,g
    result=[minimize_quant(classify,16)]
    pos=T>0
    reg_w=(weights*T)[pos]
    reg_w/=reg_w.sum()
    for j in range(1,5):
        A=minus[pos] if j==1 else X[pos]
        target=y[pos,j].clip(-2.5,2.5)
        def regression(a,grad):
            error=A@a-target
            root=np.sqrt(.16+error**2)
            loss=root@reg_w+.001*(a@a)
            if not grad:return loss
            return loss,A.T@(reg_w*error/root)+.002*a
        result.append(minimize_quant(regression,48,j==1))
    codes,scale,bias=zip(*result)
    codes=np.concatenate(codes).astype('i1')&15
    return (codes[::2]|(codes[1::2]<<4)).tobytes()+bytes(scale)+np.array(bias,'i1').tobytes()

if __name__=='__main__':
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument('manifest',type=Path)
    cli.add_argument('folder',type=Path)
    cli.add_argument('out',type=Path)
    cli.add_argument('--ratio',type=int,choices=[37,74],default=74)
    args=cli.parse_args()
    payload=train(json.loads(args.manifest.read_text()),args.folder,args.ratio/100)
    assert len(payload)==30
    args.out.write_bytes(payload)
