"""Geometry-only upper bounds on development photos, never on COCO validation."""
import json,sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from dev import iou
root,work=map(Path,sys.argv[1:])
cfg=json.loads((Path(__file__).parent/'calibration.json').read_bytes())
frames=json.loads((work/'frames.json').read_bytes())
labs=json.loads((root/'labels.json').read_bytes())[::10]
assert len(frames)==len(labs)==180
def maximum(boxes,gt):
    # Allow an oracle to select the best one-to-one matching, ignoring scores
    # and final NMS. Unselected proposals generate no false positives.
    edges=[[k for k,g in enumerate(gt) if iou(b,g)>=.5] for b in boxes]
    assigned={}
    def add(j,seen):
        for k in edges[j]:
            if k in seen:continue
            seen.add(k)
            if k not in assigned or add(assigned[k],seen):
                assigned[k]=j
                return True
        return False
    return sum(add(j,set()) for j in range(len(boxes)))

def bound(boxes,g):
    return maximum(boxes,g['gt'])
def adjust(b,g):
    d=[max(-.2,min(.2,u/4))*cfg['loc'] for u in b['extra'][2:]]
    x=max(0,b['x']+b['w']*d[0]); y=max(0,b['y']+b['h']*d[1])
    return [x,y,min(g['width']-x,b['w']*(1+d[2])),min(g['height']-y,b['h']*(1+d[3]))]
people=sum(len(g['gt']) for g in labs)
result=dict(images=len(labs),people=people,criterion='IoU >= 0.5, maximum matching before final score cut and suppression, zero FP assumed')
for name,gate in [('withoutEarlyExit',False),('withEarlyExit',True)]:
    counts=[bound([adjust(b,g) for b in f if not gate or b['enhanced']>=-2.6],g) for f,g in zip(frames,labs)]
    tp=sum(counts)
    result[name]=dict(tp=tp,fn=people-tp,maxRecall=tp/people,maxF1=2*tp/(people+tp))
print(json.dumps(result,indent=2))
