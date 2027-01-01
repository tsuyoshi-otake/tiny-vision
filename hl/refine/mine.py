"""Mine training patches and development candidates. No validation frames here."""
import sys,ctypes as ct,json,hashlib,math
from pathlib import Path
import numpy as np
from PIL import Image
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from dev import iou
root,work=map(Path,sys.argv[1:])
data=(root/'labels.json').read_bytes()
assert hashlib.sha256(data).hexdigest()=='ecd0dadda9a6a22f314706c2ca32345c0b29b3569e0be600bc62a08177231076'
labels=json.loads(data)
rng=np.random.default_rng(20270107)
lib=ct.CDLL(str((work/'desc.so').resolve()))
lib.describe.argtypes=[ct.c_void_p,ct.c_int,ct.c_int,ct.c_void_p,ct.c_void_p]
lib.describe.restype=None
candidates=json.loads((work/'p.json').read_bytes())
assert len(candidates)==3420
y=[];features=[];boxes=[];dev=[];info=[]
patch=np.empty((16,10,16),np.float32)
with (work/'train.f16').open('wb') as fw:
 for frame in candidates:
    i=frame['i'];g=labels[i]
    held=i%10==0
    flip=frame['flip']
    assert not (held and flip)
    image=Image.open(root/'data'/f"{g['id']:012d}.jpg").convert('RGBA')
    w,h=image.size
    if flip:image=image.transpose(Image.Transpose.FLIP_LEFT_RIGHT)
    p=np.asarray(image)
    def mirror(items):
        if not flip:return items
        return [[w-x-u,t,u,v] for x,t,u,v in items]
    gt=mirror(g['gt']);ignore=mirror(g['ignore'])
    if held:dev.append([i,len(y),len(frame['boxes'])])
    def emit(b,score,feat,extra):
        best,k=max([(iou(b,a),j) for j,a in enumerate(gt)]+[(0,-1)])
        skip=best<.5 and any(iou(b,a)>=.5 for a in ignore)
        ref=gt[k] if k>=0 else b
        corr=[max(-.5,min(.5,(v-u)/b[2+j%2])) for j,(v,u) in enumerate(zip(ref,b))]
        box=np.array(b,np.float32)
        lib.describe(p.ctypes.data,w,h,box.ctypes.data,patch.ctypes.data)
        fw.write(patch.astype(np.float16).tobytes())
        y.append([best,skip,*corr]);features.append([score,*feat]);boxes.append(b)
        info.append([w,h,i,held,flip,extra])
    for a in frame['boxes']:
        emit([a[key] for key in ['x','y','w','h']],a['score'],a['features'],False)
    if not held:
        # Supply jittered positives also for people the first stage missed.
        for x,t,bw,bh in gt:
            if bw<6 or bh<32:continue
            dx,dy,sx,sy=rng.normal(size=4)*[.09,.05,.12,.09]
            u,v=bw*math.exp(sx),bh*math.exp(sy)
            l=max(0,x+(.5+dx)*bw-u/2);r=min(w,x+(.5+dx)*bw+u/2)
            top=max(0,t+(.5+dy)*bh-v/2);bottom=min(h,t+(.5+dy)*bh+v/2)
            if r-l>3 and bottom-top>12:emit([l,top,r-l,bottom-top],0,[0]*36,True)
np.savez(work/'data.npz',y=y,features=features,boxes=boxes,info=info,dev=dev)
print('patches',len(y),'extra',sum(i[-1] for i in info),'development',len(dev))
