"""Trace proposal coverage. Reconstruct the frozen ELF output without changing any rule."""
import hashlib,json,ctypes as C,sys,subprocess,struct
from pathlib import Path
from PIL import Image
import numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parent.parent))
from dev import iou

here=Path(__file__).resolve().parent
root=Path(sys.argv[1])
lib=C.CDLL(sys.argv[2])
lib.trace.argtypes=[C.c_void_p,C.c_int,C.c_int,C.POINTER(C.POINTER(C.c_int))]
cfg=json.loads((here/'results/selected.json').read_text())
evaluation=len(sys.argv)>3
if evaluation:
    from summarize import match as score_boxes, load, LABELS
    split=sys.argv[3]
    assert split in ('fixed','fresh')
    folder=Path(sys.argv[4])
    fixed=load(LABELS)
    labels=fixed['val8']+fixed['check8'] if split=='fixed' else load(here.parent/'holdout2/labels.json')
    assert len(labels)==(500 if split=='fixed' else 200)
    decoder=subprocess.Popen(['node',here/'rgba.cjs',root],stdin=subprocess.PIPE,stdout=subprocess.PIPE)
else:
    buf=(root/'labels.json').read_bytes()
    assert hashlib.sha256(buf).hexdigest()=='ecd0dadda9a6a22f314706c2ca32345c0b29b3569e0be600bc62a08177231076'
    labels=json.loads(buf)[::10]
stages=['first_gate','after_tree_gate','after_cutoff','predicted_shape']
wins=dict.fromkeys(stages,0)
upper=dict.fromkeys(stages,0)
# Partition the round 1 hits lost by round 2 according to the earliest missing proposal.
losses=dict.fromkeys(stages+['ranking_nms_or_matching'],0)
matched=0
routes=np.zeros(4,np.int64)
def match(a,b):
    x,y,w,h=a.T
    u,v,r,s=b[:4]
    z=np.maximum(0,np.minimum(x+w,u+r)-np.maximum(x,u))*np.maximum(0,np.minimum(y+h,v+s)-np.maximum(y,v))
    return (3*z >= w*h+r*s)
def transform(rows,k,width):
    x,y,w,h=rows[:,:4].T
    dx=w*cfg['grow'][k]>>5
    bx=np.maximum(0,x-dx)
    return np.stack([bx,y,np.minimum(width,x+w+dx)-bx,h-(h*cfg['trim'][k]>>5)],1)
with subprocess.Popen([here/'person'],stdin=subprocess.PIPE,stdout=subprocess.PIPE) as child:
    for g in labels:
        key=f"{g['id']:012d}"
        if evaluation:
            now=load(folder/'newhl'/split/(key+'.json'))
            old=load(folder/'old'/split/(key+'.json'))
            w,h=now['w'],now['h']
            decoder.stdin.write((key+'\n').encode())
            decoder.stdin.flush()
            image=decoder.stdout.read(4*w*h)
            assert hashlib.sha256(image).hexdigest()==now['rgba']==old['rgba']
            hits=score_boxes(g,now['hl'])[0]
            missing=score_boxes(g,old['hl'])[0]-hits
            matched+=len(hits)
        else:
            with Image.open(root/'data'/(key+'.jpg')) as im:
                w,h=im.size
                image=im.convert('RGBA').tobytes()
        ptr=C.POINTER(C.c_int)()
        n=lib.trace(image,w,h,C.byref(ptr))
        rows=np.ctypeslib.as_array(ptr,shape=(n,8)) if n else np.empty((0,8),np.int32)
        routes+=np.bincount(rows[:,7],minlength=4)
        first=np.ones(n,dtype=bool)
        second=rows[:,5]>=cfg['REJECT']
        third=second & (rows[:,6]>=cfg['CUTOFF'])
        shapes=np.stack([transform(rows,k,w) for k in range(4)],axis=0)
        final=shapes[rows[:,7],np.arange(n)]
        for key,mask in zip(stages,[first,second,third,third]):
            wins[key]+=int(mask.sum())
        # Opportunistic upper bounds, not one-to-one recall or a deployable rule.
        for j,b in enumerate(g['gt']):
            possible=np.any([match(a,b) for a in shapes],axis=0)
            flags=[(possible&mask).any() for mask in (first,second,third)]
            flags.append((match(final,b)&third).any())
            for key,flag in zip(stages,flags):
                upper[key]+=int(flag)
            if evaluation:
                if j in hits:assert all(flags)
                if j in missing:
                    stage=next((k for k,flag in zip(stages,flags) if not flag),'ranking_nms_or_matching')
                    losses[stage]+=1
        good=np.flatnonzero(third)
        order=good[np.argsort(-rows[good,6],kind='stable')][:256]
        found=[]
        for i in order:
            box=tuple(map(int,final[i]))+(int(rows[i,6]),)
            if not any(100*iou(box,a)>=cfg['NMS'] for a in found):found.append(box)
        if evaluation:
            observed=[tuple(b[k] for k in ('x','y','w','h','score')) for b in now['hl']['boxes']]
        else:
            child.stdin.write(struct.pack('<II',w,h)+image)
            child.stdin.flush()
            count,=struct.unpack('<i',child.stdout.read(4))
            observed=list(struct.iter_unpack('<5i',child.stdout.read(count*20)))
        assert observed==found,(g['id'],observed,found)
    child.stdin.close()
    assert child.wait()==0
report=dict(developmentImages=len(labels),people=sum(len(r['gt']) for r in labels),
    stageCounts=wins,routeIfEvaluatedForAll=routes.tolist(),overlapUpperBounds=upper,exactReplay=True)
if evaluation:
    decoder.stdin.close()
    assert decoder.wait()==0
    report.update(split=split,images=report.pop('developmentImages'),tp=matched,round1HitsLost=losses)
print(json.dumps(report,indent=2))
