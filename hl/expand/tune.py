"""Fine-tune the round-six verifier on candidates corrected by the new ranker."""
import time,sys
from pathlib import Path
import numpy as np
import torch
from torch import nn
from torch.nn import functional as fn
from sklearn.metrics import average_precision_score
work=Path(sys.argv[1])
seed=20270108
torch.manual_seed(seed)
torch.set_num_threads(4)
torch.use_deterministic_algorithms(True)
rng=np.random.default_rng(seed)
d=np.load(work/'data.npz')
raw=np.memmap(work/'train.f16',mode='r',dtype=np.float16).reshape(-1,16,10,16)
y=d['y']; info=d['info'];held=info[:,3].astype(bool)
assert len(y)==len(raw) and len(d['dev'])==180 and held.sum()==d['dev'][:,2].sum()
dev=np.where(held & (y[:,1]==0))[0]
train=~held & (y[:,1]==0)
pos=np.where(train & (y[:,0]>=.5))[0]
neg=np.where(train & (y[:,0]<.5))[0]
# Increase sampling of patches the earlier detector scored highly. Include
# easy negatives too so that the verifier sees the whole score range.
prior=d['features'][:,1]
pneg=1+2*(prior[neg]>-1.5)+2*(prior[neg]>-.9)
pneg=pneg/pneg.sum()
# Do not let synthetic positives dominate the real candidate distribution.
ppos=1.+1.2*(info[pos,5]==0)
ppos=ppos/ppos.sum()
target=np.clip((y[:,0]-.28)/.42,0,1)
labels=torch.tensor(np.c_[target,y[:,0],y[:,2:]],dtype=torch.float32)
layout=[(16,24,1),(24,24,2),(24,32,1),(32,48,2),(48,48,1)]
layers=[]
for c,k,s in layout:layers.extend([nn.Conv2d(c,k,3,s,1,bias=False),nn.BatchNorm2d(k),nn.ReLU()])
net=nn.Sequential(*layers,nn.Flatten(),nn.Dropout(.25),nn.Linear(48*4*3,6)).to(memory_format=torch.channels_last)
net.load_state_dict(torch.load(sys.argv[2],map_location='cpu',weights_only=True))
nepoch=10;steps=120;bs=160
opt=torch.optim.AdamW(net.parameters(),lr=.0007,weight_decay=.018)
schedule=torch.optim.lr_scheduler.OneCycleLR(opt,.00085,epochs=nepoch,steps_per_epoch=steps,pct_start=.12)
print('train',len(pos),len(neg),'dev',len(dev),'parameters',sum(t.numel() for t in net.parameters()),flush=True)
def batch(indices):
    return torch.from_numpy(raw[indices]).float().permute(0,3,1,2)
best=-1
for epoch in range(nepoch):
    start=time.monotonic()
    loss_sum=0.
    net.train()
    batchids=np.stack([rng.choice(pos,size=(steps,bs//2),p=ppos),rng.choice(neg,size=(steps,bs//2),p=pneg)],axis=2).reshape(steps,bs)
    for ids in batchids:
        x=batch(ids)
        # Vary contrast and decorrelate individual HOG bins a little.
        x=x*torch.empty((bs,16,1,1)).uniform_(.80,1.20)+.045*torch.randn_like(x)
        t=labels[ids]
        pred=net(x)
        cls=fn.binary_cross_entropy_with_logits(pred[:,0],t[:,0])
        loc=fn.smooth_l1_loss(pred[:,2:],t[:,2:]*4,beta=.45,reduction='none')
        quality=fn.smooth_l1_loss(pred[:,1],t[:,1]*3,beta=.45)
        loss=cls+.38*quality+1.25*(loc.mean(1)*(t[:,1]>.36)).mean()
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step();schedule.step()
        loss_sum+=loss.item()
    net.eval()
    with torch.no_grad():
        zz=torch.cat([net(batch(dev[j:j+bs])) for j in range(0,len(dev),bs)]).numpy()
    cuts=[]
    for z in [zz[:,0],prior[dev]+.6*zz[:,0]]:
        cuts.append(average_precision_score(y[dev,0]>=.5,z))
    print(epoch+1,round(loss_sum/steps,4),[round(c,5) for c in cuts],round(time.monotonic()-start,2),flush=True)
    if cuts[1]>best:
        best=cuts[1]
        torch.save(net.state_dict(),work/'best.pt')
        (work/'best.txt').write_text(str(epoch+1)+'\n')
   
