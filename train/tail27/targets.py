"""Make center and offset targets for the small-person branch. No dev labels."""
from pathlib import Path
import argparse
import json
import sys
import numpy as np

sys.path.insert(0,str(Path(__file__).resolve().parent.parent/'wide26'))
from head import hits


def examples(row, path):
    with path.open('rb') as f:
        meta=json.loads(f.readline())
        raw=np.frombuffer(f.read(),'<f4').reshape(-1,65)
    assert row['id']==meta['id']
    levels=np.asarray(meta['levels'])
    if not len(levels):
        return None
    seen=hits(row,meta['base'])
    W,_,scale,_=np.repeat(levels,levels[:,3].astype(int),axis=0).T
    k=raw[:,0].astype(int)
    x=k%W+1.5
    y=k//W+5.5
    rank=np.arange(len(k))-np.repeat(np.r_[0,np.cumsum(levels[:-1,3])],levels[:,3].astype(int))
    label=np.zeros((len(k),8),np.float32)
    keep=np.ones(len(k),bool)
    for i,g in enumerate(row['gt']+row['ignore']):
        w,h=g['w'],g['h']
        if w<=0 or h<=0:continue
        dx=(g['x']+w*.5)/scale-x
        dy=(g['y']+h*.5)/scale-y
        dh=np.log(h/(12*scale))
        dist=(dx/1.35)**2+(dy/1.8)**2+(dh/.29)**2
        if i>=len(row['gt']):
            keep[dist<3]=False
            continue
        t=np.exp(-.5*dist)
        take=(t>label[:,0])&(t>.06)&(abs(dx)<w/(2*scale))&(abs(dy)<h/(2*scale))
        if not take.any():continue
        label[take,0]=t[take]
        label[take,1]=dx[take]
        label[take,2]=dy[take]/1.5
        label[take,3]=np.log(w/h/.5)*2.25
        label[take,4]=dh[take]*4
        label[take,5:]=[float(i not in seen),w/h,h]
    # Include frozen-B hard negatives and random grid locations. Avoid
    # teaching the learner that mid-scale responses are always background.
    pos=label[:,0]>0
    rng=np.random.default_rng(row['id'])
    mask=pos|(keep&((rank<18)|(rng.random(len(k))<.16)))
    return np.column_stack((raw[mask,1:],label[mask]))


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('manifest',type=Path)
    p.add_argument('folder',type=Path)
    p.add_argument('out',type=Path)
    args=p.parse_args()
    n=total=pos=0
    with args.out.open('wb') as f:
        for r in json.loads(args.manifest.read_text()):
            a=examples(r,args.folder/(str(r['id'])+'.bin'))
            if a is None:continue
            assert np.isfinite(a).all()
            f.write(a.astype('<f4',copy=False).tobytes())
            n+=1
            total+=len(a)
            pos+=int(np.sum(a[:,64]>0))
    print(f'images={n} cells={total} positive={pos}')
