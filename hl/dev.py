"""Compare proposals only on the held-back development split."""
import json, sys
from pathlib import Path
import numpy as np

def iou(a,b):
    x,y,w,h=a[:4]
    u,v,r,s=b[:4]
    z=max(0,min(x+w,u+r)-max(x,u))*max(0,min(y+h,v+s)-max(y,v))
    return z/(w*h+r*s-z or 1)

def evaluate(labels,predictions,nms=40,limit=64):
    scores=[]
    for g,raw in zip(labels,predictions,strict=True):
        seen=[]
        left=g['gt'][:]
        for b in raw[:limit].tolist():
            if any(100*iou(a,b)>=nms for a in seen): continue
            seen.append(b)
            q,i=max([(iou(a,b),i) for i,a in enumerate(left)]+[(0,-1)])
            if q>=.5:
                left.pop(i)
                scores.append((b[4],1))
            elif not any(iou(a,b)>=.5 for a in g['ignore']):
                scores.append((b[4],0))
    total=sum(len(g['gt']) for g in labels)
    scores.sort(reverse=True)
    best=(0,)
    tp=0
    for i,(score,y) in enumerate(scores,1):
        tp+=y
        if i==len(scores) or scores[i][0]!=score:
            best=max(best,(round(200*tp/(total+i),3),score,tp,i-tp,total-tp))
    return best

def load(path):
    with np.load(path) as p:
        return [p[k] for k in p.files]

if __name__=='__main__':
    labels=json.load(open(sys.argv[1]))[::10]
    print('GT',sum(len(g['gt']) for g in labels),'F1 / cutoff / TP / FP / FN')
    for f in sys.argv[2:]:
        pred=load(f)
        print(f,evaluate(labels,pred),flush=True)
