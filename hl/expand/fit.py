"""Fit a shared score and offset regressor on the expanded proposals only."""
from pathlib import Path
import os
for name in ('OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','OMP_NUM_THREADS'):
    os.environ[name]='1'
import sys,json,hashlib
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'hybrid'))
from fit import matrix

seed=17012027
torch.manual_seed(seed)
torch.use_deterministic_algorithms(True)
torch.set_num_threads(1)
rng=np.random.default_rng(seed)
source,cache=map(Path,sys.argv[1:3])
data=(source/'labels.json').read_bytes()
assert hashlib.sha256(data).hexdigest()=='ecd0dadda9a6a22f314706c2ca32345c0b29b3569e0be600bc62a08177231076'
labels=json.loads(data)
files=['train0','train1','train2','dev0']
blocks=[]
meta=[]
for file in files:
    raw=np.fromfile(cache/(file+'.bin'),np.float32).reshape(-1,210)
    index=json.loads((cache/(file+'.json')).read_bytes())
    offset=0
    for record in index['meta']:
        n=record['stats']['candidates']
        i,flip=record['i'],record['flip']
        assert (i%10!=0)==file.startswith('train') and (not flip or i%10!=0)
        assert np.all(raw[offset:offset+n,208:]==[i,flip])
        meta.append((i,flip,n))
        offset+=n
    assert offset==len(raw)
    blocks.append(raw)
assert len(meta)==len({(i,f) for i,f,n in meta})==3420
records=np.vstack(blocks)
del blocks
assert np.isfinite(records).all()
features=records[:,4:208].copy()
target=np.empty((len(records),6),np.float32)
offset=0
for i,flip,n in meta:
    if not n:continue
    g=labels[i]
    def boxes(k):
        if not flip:return g[k]
        return [[g['width']-x-w,y,w,h] for x,y,w,h in g[k]]
    gt=boxes('gt')
    s=slice(offset,offset+n)
    a=records[s,:4].astype(float)
    u=matrix(a,gt)
    best=u.max(1,initial=0)
    skip=(best<.5)&(matrix(a,boxes('ignore')).max(1,initial=0)>=.5)
    ref=np.asarray(gt)[u.argmax(1)] if gt else a
    delta=(ref-a)/a[:,[2,3,2,3]]
    target[s]=np.c_[best,skip,delta.clip(-.55,.55)]
    offset+=n
assert offset==len(features)
train=(records[:,208]%10!=0)&(target[:,1]==0)
dev=np.nonzero((records[:,208]%10==0)&(target[:,1]==0))[0]
idx=np.nonzero(train)[0]
positive=target[:,0]>=.5
# Calibrate a cheap prefilter on the original 36 values. It only skips
# extremely unlikely rows. Train the new scoring model on the entire set.
x=features[train,:36]
mean=x.mean(0,dtype=np.float64)
scale=x.std(0,dtype=np.float64).clip(.04)
prefilter=LogisticRegression(C=.025,max_iter=160).fit((x-mean)/scale,positive[train])
coef=prefilter.coef_[0]/scale
bias=prefilter.intercept_[0]-mean@coef
cheap=np.r_[bias,coef].astype('<f2')
logits=features[:,:36]@cheap[1:].astype('f')+float(cheap[0])
shift=features[train].mean(0,dtype=np.float64).astype('<f2')
inv=(1/features[train].std(0,dtype=np.float64).clip(.025)).astype('<f2')
features-=shift.astype('f');features*=inv.astype('f')
x=torch.from_numpy(features.clip(-7,7))
del features,records
q=target[:,0]
t=torch.from_numpy(np.c_[((q-.34)/.29).clip(0,1),q,target[:,2:]*4].astype('f'))
model=nn.Sequential(nn.Linear(204,80),nn.ReLU(),nn.Dropout(.23),
                    nn.Linear(80,48),nn.ReLU(),nn.Dropout(.12),nn.Linear(48,6))
epochs=18
bs=1024
opt=torch.optim.AdamW(model.parameters(),lr=.002,weight_decay=.04)
lr=torch.optim.lr_scheduler.OneCycleLR(opt,.003,epochs=epochs,steps_per_epoch=(len(idx)+bs-1)//bs,pct_start=.11)
stats=dict(seed=seed,trainingRows=len(idx),trainingMatches=int(positive[idx].sum()),developmentRows=len(dev),
           frames=len(meta),allCandidates=len(x),prefilterAtMinus6=dict(
            kept=int((logits[dev]>=-6).sum()),lostMatches=int(((logits[dev]<-6)&positive[dev]).sum())),epochs=[])
print(stats,flush=True)
best=-1
for ep in range(epochs):
    model.train()
    order=rng.permutation(idx)
    for start in range(0,len(idx),bs):
        v=order[start:start+bs]
        z=model(x[v]+torch.randn(len(v),204)*.035)
        y=t[v]
        loss=F.binary_cross_entropy_with_logits(z[:,0],y[:,0])
        iou_loss=F.smooth_l1_loss(z[:,1],3*y[:,1],beta=.45)
        loc=F.smooth_l1_loss(z[:,2:],y[:,2:],beta=.38,reduction='none').mean(1)
        loss=loss+.25*iou_loss+1.35*(loc*(y[:,1]>.32)).mean()
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step();lr.step()
    model.eval()
    with torch.no_grad():
        pred=model(x[dev]).numpy()
    ap=float(average_precision_score(positive[dev],pred[:,0]+.6*pred[:,1]))
    good=positive[dev]
    mae=float(np.mean(np.abs(pred[good,2:]/4-target[dev[good],2:])))
    metric=ap-.3*mae
    stats['epochs'].append(dict(epoch=ep+1,ap=ap,boxMAE=mae))
    print(ep+1,round(ap,5),round(mae,5),flush=True)
    if metric>best:
        best=metric
        stats['chosenEpoch']=ep+1
        values=[cheap,shift,inv]
        for layer in model:
            if isinstance(layer,nn.Linear):
                values.extend([layer.bias.detach().numpy(),layer.weight.detach().numpy().flatten()])
        packed=np.concatenate(values).astype('<f2')
        assert np.isfinite(packed).all()
        packed.tofile(cache/'rank.f16')
        stats['bytes']=len(packed)*2
        stats['sha256']=hashlib.sha256(packed.tobytes()).hexdigest()
(cache/'fit.json').write_text(json.dumps(stats,indent=2)+'\n')
