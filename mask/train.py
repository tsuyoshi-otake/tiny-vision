"""Train 66-byte pedestrian mask on /tmp/ped manifests. No image files written."""
from pathlib import Path
from PIL import Image,ImageDraw
import json, subprocess, os
import numpy as np
from scipy.special import expit
from scipy.optimize import minimize
ROOT=Path(__file__).resolve().parent
DATA=Path(os.getenv('WORK','/tmp/ped'))
def load(kind):
    out=[]
    rows=json.loads((DATA/('extra.json' if kind=='extra' else 'set.json')).read_text())
    for r in rows:
        if kind!=r['split']:continue
        rgb=np.asarray(Image.open(r['file']).convert('RGB'))
        height,width=rgb.shape[:2]
        if 'mask' in r:labels=np.asarray(Image.open(r['mask']))
        for g in r['gt']:
            if 'poly' in g:
                blank=Image.new('L',(width,height))
                ImageDraw.Draw(blank).polygon([tuple(p) for p in g['poly']],fill=1)
                valid=np.asarray(blank)
            else:
                valid=labels==g['id']
            x=g['x']+g['w']*.5-g['h']*.25
            xx=np.clip(np.floor(x+(np.arange(32)+.5)*g['h']/64).astype(int),0,width-1)
            yy=np.clip(np.floor(g['y']+(np.arange(64)+.5)*g['h']/64).astype(int),0,height-1)
            out.append(np.dstack([rgb[yy[:,None],xx],valid[yy[:,None],xx]]).astype(np.uint8))
    return np.stack(out)
def book(k):
    return (np.arange(256,dtype=np.int64)[:,None]**np.arange(11,11+k,dtype=np.int64))>>57

def pack(x,k):
    d=book(k)
    return np.argmin(((x.reshape(-1,1,k)-d[None])**2).sum(-1),axis=1).astype('u1')

def prior(pixels):
    m=pixels[...,3].mean(0)
    m=(m[:,:16]+m[:,::-1][:,:16])/2
    yy,xx=np.indices((64,16))
    index=(yy//4)*6+np.floor((xx+.5)*6/16).astype(int)
    prob=np.bincount(index.ravel(),weights=m.ravel())/np.bincount(index.ravel())
    logits=np.log((prob+.01)/(1.01-prob))
    return pack(logits*14,3).tobytes()

def runmode(mode,pix,b):
    return subprocess.check_output(['node',str(ROOT/'run.cjs'),mode],input=b+pix.tobytes())

def metrics(pix,b):
    out=np.frombuffer(runmode('predict',pix,b),np.uint8).reshape(pix.shape[:3]).astype(bool)
    gt=pix[...,3]>0
    i=(out&gt).sum((1,2));u=(out|gt).sum((1,2))
    return dict(n=len(gt),iou=float((i/np.maximum(1,u)).mean()),micro_iou=float(i.sum()/u.sum()),pixel_acc=float((out==gt).mean()))

def train_features(pix,p,count=170000):
    per=max(1,min(2048,round(count/len(pix))))
    parts=[]
    for i in range(0,len(pix),256):
        part=pix[i:i+256]
        raw=subprocess.check_output(['node',str(ROOT/'run.cjs'),'sample',str(per)],input=p+bytes(34)+part.tobytes())
        parts.append(np.frombuffer(raw,dtype='<f4').reshape(-1,69))
    X=np.vstack(parts)
    return X[:,:68],X[:,68]

def fit(pix):
    p=prior(pix)
    X,y=train_features(pix,p)
    return fit_pixels(p,X,y)

def fit_pixels(p,X,y):
    X=X.astype(float)
    y=y.astype(float)
    def loss(w):
        scores=X@w
        return np.logaddexp(scores,0).sum()-y@scores+5*w@w,X.T@(expit(scores)-y)+10*w
    result=minimize(loss,np.zeros(68),jac=True,method='L-BFGS-B',options={'maxiter':120})
    target=result.x
    H=(X.T*(expit(X@target)*expit(-X@target)))@X+np.eye(68)*10
    best=None
    for scale in (10,14,18,21,24,28,32,36,42,50):
        d=book(2)/scale
        seeds=pack(target*scale,2)
        r=d[seeds].ravel()-target
        for sweep in range(8):
            for j in range(34) if sweep%2==0 else reversed(range(34)):
                sl=slice(j*2,j*2+2)
                delta=d-d[seeds[j]]
                risk=delta@(2*H[sl]@r)+(delta@H[sl,sl]*delta).sum(1)
                idx=np.argmin(risk)
                r[sl]+=delta[idx]
                seeds[j]=idx
        error=r@H@r
        if best is None or best[0]>error:best=error,seeds.copy(),scale
    print('quant residual, scale',best[0],best[2],flush=True)
    return p+best[1].tobytes()


def corpus(name,folder):
    path=folder/(name+'.mask')
    a=np.memmap(path,dtype='u1',mode='r').reshape(-1,64,32,4)
    if a[...,3].max()>1:raise ValueError('Unknown mask encoding')
    return a

def train_model(kind,folder):
    old=np.concatenate([load('train'),load('extra')])
    if kind=='ablation':
        return fit(old),dict(penn=296,previous=93)
    add=corpus('coco',folder)
    counts=dict(penn=296,previous=93,coco=len(add))
    if kind=='mot':
        mot=corpus('mot',folder)
        counts['mot']=len(mot)
        add=np.concatenate([add,mot])
    full=np.concatenate([old,add])
    if kind=='balanced':
        # Include every teacher mask in the prior and use the same number of observations per source.
        p=prior(full)
        a,b=train_features(old,p,85000)
        c,d=train_features(add,p,85000)
        return fit_pixels(p,np.vstack([a,c]),np.r_[b,d]),counts
    return fit(full),counts

if __name__=='__main__':
    from dev import loaddev
    import argparse
    ap=argparse.ArgumentParser()
    ap.add_argument('--kind',choices=['coco','ablation','balanced','mot'],default='balanced')
    ap.add_argument('--out',type=Path)
    ap.add_argument('--folder',type=Path,default=Path(os.getenv("TEACH","/tmp/teach")))
    args=ap.parse_args()
    out=args.out if args.out is not None else ROOT/('v2-replay.bin' if args.kind=='balanced' else args.kind+'.bin')
    b,counts=train_model(args.kind,args.folder)
    assert len(b)==66
    out.write_bytes(b)
    data={'source':args.kind,'instances':counts,'penn_val':metrics(load('val'),b)}
    if (args.folder/'dev.json').is_file():
        data['coco_dev']=metrics(loaddev(args.folder/'dev.json'),b)
    out.with_suffix('.json').write_text(json.dumps(data,indent=2)+'\n')
    print(data,flush=True)
