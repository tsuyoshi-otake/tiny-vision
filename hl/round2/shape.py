"""Learn four-leaf trees that route proposals to alternative body rectangles."""
from boost import *
import sys

def columns(meta):
    a=meta[:,8:]>>10
    a[:,:2]-=64
    x,y,w,h,s,raw,W,H=meta[:,:8].T
    return np.column_stack((a,(raw>>10)-160,(s>>10)-192,h>>2,128*h//H,
            (2*y+h)*64//H,abs(2*x+w-W)*128//W,a[:,0]+a[:,1],a[:,2]+a[:,3]))

def learn_shapes(x,q,mode):
    # Only matched training windows are used for box geometry.
    chosen=q.max(axis=1)>=500
    x=x[chosen]
    scores=q[chosen].astype(np.int64)
    if mode==0:scores=300*(scores>=500)+scores
    if mode==1:scores=np.maximum(scores-400,0)
    if mode==2:scores=(scores>=500).astype(np.int64)*1000
    if mode==3:scores=np.maximum(scores-520,0)**2
    t=np.zeros(13,dtype=np.uint8)
    def node(g,at):
        if at>=3:
            k=np.argmax(scores[g].sum(axis=0))
            t[9+at-3]=k
            return
        best=(-1,)
        for j in range(12):
            z=(x[g,j]+128).clip(0,255)
            bins=np.zeros((256,4),np.int64)
            np.add.at(bins,z,scores[g])
            left=bins.cumsum(axis=0)
            n=np.bincount(z,minlength=256).cumsum()
            right=left[-1]-left
            count=left.max(axis=1)+right.max(axis=1)
            count[(n<200)|(n>len(g)-200)]=-1
            cut=int(count.argmax())
            best=max(best,(int(count[cut]),j,cut-128))
        _,j,cut=best
        if best[0]<0:cut=0
        t[3*at]=j
        t[3*at+2]=cut%256
        yes=x[g,j]>cut
        node(g[~yes],2*at+1)
        node(g[yes],2*at+2)
    node(np.arange(len(scores)),0)
    return t

def main():
    run=Path(sys.argv[1])
    _,meta,_=read(run,'train')
    x=columns(meta)
    quality=np.load(run/'quality.npy')
    trees=[learn_shapes(x,quality,k) for k in range(4)]
    # Explicit partial-body candidates are also compared, including when
    # no root-to-leaf path selected a fourth category in the greedy fit.
    for threshold in (8,20,32):
        for torso in (-4,4):
            trees.append(np.array([3,0,threshold,2,0,torso%256,7,0,46,3,2,0,1],np.uint8))
    for i,t in enumerate(trees):
        print(i,t.tolist())
    np.save(run/'shape.npy',trees)
if __name__=='__main__':main()
