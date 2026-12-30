import sys,os,time,numpy as np,torch,torch.nn as nn,torch.nn.functional as F,copy,json,math
from prepare import root
torch.set_num_threads(int(os.getenv("THREADS",4)))
torch.set_num_interop_threads(1)
torch.manual_seed(325)
class Grid(nn.Module):
 def __init__(self,size=12):
  super().__init__()
  self.register_buffer('shift',torch.tensor([44.]*8+[137,115,142,124,94,128,90]))
  self.register_buffer('scale',torch.tensor([37.]*8+[42,64,54,45,60,64,81]))
  self.conv=nn.Sequential()
  for i,d in enumerate((1,1,2,3)):
   self.conv.append(nn.Conv2d(15 if i==0 else size,size,3,dilation=(d,1),bias=False))
   self.conv.append(nn.BatchNorm2d(size))
   self.conv.append(nn.SiLU())
  self.conv.append(nn.Conv2d(size,5,1))
  self.conv[-1].bias.data[0]=-2
 def forward(self,x):
  x=(x.float()-self.shift)/self.scale
  return self.conv(x.permute(0,3,1,2)).permute(0,2,3,1)
def loss(pred,t):
 prob=pred[...,0].sigmoid()
 cls=t[...,0].pow(.65)
 weight=(.08+(prob-cls).abs()**2)*t[...,5]
 cl=F.binary_cross_entropy_with_logits(pred[...,0],cls,reduction='none')*weight
 rg=F.smooth_l1_loss(pred[...,1:],t[...,1:5],reduction='none',beta=.5).sum(-1)
 r=(rg*cls).sum()/cls.sum().clamp(min=1)
 c=cl.sum()/cls.sum().clamp(min=1)
 return c+r*.15,c.detach(),r.detach()
mirror=[0,7,6,5,4,3,2,1,8,9,10,11,12,13,14]
def data(keys):
 rows=[]
 for key in keys:
  p=root/(key+'.bin')
  x=np.memmap(p,'u1','c').reshape(-1,25,19,15)
  y=np.memmap(root/(key+'.lab'),'e','c').reshape(-1,11,11,6)
  assert len(x)==len(y)
  rows.append((torch.from_numpy(x),torch.from_numpy(y)))
 return rows
def gen(ds,batch):
 batches=[]
 for k,(x,y) in enumerate(ds):
  for j in torch.randperm(len(x)).split(batch):
   batches.append((k,j))
 for ix in torch.randperm(len(batches)):
  k,j=batches[ix]
  x,y=ds[k];u=x[j];v=y[j].float()
  if torch.rand(())<.5:
   u=u.flip(2).index_select(3,torch.tensor(mirror));v=v.flip(2);v[...,1]*=-1
  yield u,v
def train(name,epochs,size):
 keys=[k+'-'+str(i) for k in ['crowd'] for i in range(3)]
 d=data(keys)
 net=Grid(size).to(memory_format=torch.channels_last)
 print(name,keys,sum(p.numel() for p in net.parameters()),flush=True)
 opt=torch.optim.AdamW(net.parameters(),lr=.006,fused=True)
 ema=copy.deepcopy(net).eval()
 for p in ema.parameters():p.requires_grad=False
 for e in range(epochs):
  t=time.time()
  net.train()
  if e==8:
   keys+=['train5-'+str(i) for i in range(3)];d=data(keys)
  avg=[]
  opt.param_groups[0]['lr']=.006*min(1.,(1+math.cos(math.pi*max(0,e-epochs*.55)/(epochs*.45)))*.46+.09)
  for i,(x,y) in enumerate(gen(d,int(os.getenv('BATCH',128)))):
   opt.zero_grad(set_to_none=True)
   pred=net(x)
   l,c,r=loss(pred,y); l.backward()
   opt.step()
   with torch.no_grad():
    torch._foreach_lerp_(list(ema.parameters()),list(net.parameters()),.03 if e>0 else .15)
    for u,v in zip(ema.buffers(),net.buffers()):u.copy_(v)
   avg.append([float(l.detach()),float(c),float(r)])
  print(e+1,'%.2fs'%(time.time()-t),*np.mean(avg,axis=0).round(5),flush=True)
  if (e+1)%3==0 or e==0 or e+1==epochs:
   torch.save(ema.state_dict(),root/f'{name}{e+1}.pth')
if __name__=='__main__':train(sys.argv[1],int(sys.argv[2]),int(sys.argv[3]))
