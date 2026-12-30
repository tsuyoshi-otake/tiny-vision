"""A reflection-equivariant sliding-window network with tied pair normalization."""
from pathlib import Path
from quant import *
D=Path(os.getenv('T7','/mnt/t7'))
D.mkdir(exist_ok=True)
class Pair(nn.Module):
 def __init__(self):
  super().__init__()
  self.register_buffer('shift',torch.tensor([44.]*8+[137,115,142,124,94,128,90]))
  self.register_buffer('scale',torch.tensor([37.]*8+[42,64,54,45,60,64,81]))
  self.ks=[(15,3,1),(16,3,1),(16,3,1),(16,3,2),(16,1,2)]
  self.k=nn.ModuleList(nn.Conv2d(c,8,(3,w),bias=False)for c,w,d in self.ks)
  self.bn=nn.ModuleList(nn.BatchNorm2d(8) for _ in self.ks)
  self.last=nn.Conv2d(8,5,1)
  self.last.bias.data.copy_(torch.tensor([-2.,0.,0.,0.,0.]))
  self.register_buffer('mirror',torch.tensor(mirror))
  self.register_buffer('swap',torch.tensor([*range(8,16),*range(8)]))
  self.register_buffer('sign',torch.tensor([1.,-1.,1.,1.,1.]))
  self.steps=nn.ParameterList(nn.Parameter(torch.ones(8 if i<5 else 5))for i in range(6))
  self.qat=False
 def initquant(self):
  for j,u in enumerate([*self.k,self.last]):
   self.steps[j].data.copy_(nearest(u.weight,3 if j<5 else 7))
  self.qat=True
 def weight(self,j):
  w=(self.k[j]if j<5 else self.last).weight
  if not self.qat:return w
  k=3 if j<5 else 7
  s=self.steps[j][:,None,None,None]
  a=(w/s).clamp(-k-1,k)
  return (a+(a.round()-a).detach())*s
 def forward(self,x,features=False):
  x=((x.float()-self.shift)/self.scale).permute(0,3,1,2)
  for i,(c,w,d) in enumerate(self.ks):
   a=self.weight(i)
   b=a.index_select(1,self.swap if i else self.mirror).flip(3)
   y=F.conv2d(x,torch.cat((a,b)),dilation=(d,1))
   n,_,h,u=y.shape
   y=y.permute(0,2,3,1).reshape(n,h,u*2,8).permute(0,3,1,2)
   y=F.silu(self.bn[i](y)).permute(0,2,3,1).reshape(n,h,u,16)
   x=y.permute(0,3,1,2)
  v=self.weight(5)
  w=torch.cat((v,v*self.sign[:,None,None,None]),1)
  z=F.conv2d(x,w,self.last.bias*self.sign.abs()*torch.tensor([1.,0.,1.,1.,1.])).permute(0,2,3,1)
  if features:return z,y
  return z
def sample(data,batch=192):
 keys=[torch.randperm(len(x)) for x,y in data]
 sizes=[67,78,27,20] if len(data)==4 else [45,48,18,16,65]
 for j in range(int(os.getenv('BATCHES','164'))):
  pieces=[(x[z],y[z])for (x,y),p,size in zip(data,keys,sizes)for z in [p[torch.arange(j*size,(j+1)*size)%len(p)]]]
  u=torch.cat([p[0]for p in pieces])
  v=torch.cat([p[1]for p in pieces]).float()
  if torch.rand(())<.5:
   u=u.flip(2).index_select(3,torch.tensor(mirror));v=v.flip(2);v[...,1]*=-1
  yield u,v

def train_model(key,epochs,qat=0,source=None):
 ds=data(['dense'+k+'-0' for k in ['crowd','train5','train6','neg6']])
 if os.getenv('ADD'):ds.extend(data([os.environ['ADD']]))
 model=Pair().to(memory_format=torch.channels_last)
 if source:model.load_state_dict(torch.load(D/(source+'.pth'),weights_only=True))
 if qat:model.initquant()
 ema=copy.deepcopy(model).eval()
 opt=torch.optim.AdamW([dict(params=[p for n,p in model.named_parameters() if not n.startswith('steps.')]),dict(params=model.steps,weight_decay=0.)],lr=.006,fused=True)
 for e in range(epochs):
  t0=time.time();ls=[]
  opt.param_groups[0]['lr']=float(os.getenv('LR',.001 if qat else .006))*(.12+.88*math.cos(math.pi*.5*max(0,(e/epochs-.24)/.76))**2)
  opt.param_groups[1]['lr']=.13*opt.param_groups[0]['lr']
  for u,v in sample(ds):
   opt.zero_grad(set_to_none=True)
   y=model(u)
   l,c,r=loss(y,v)
   l.backward();opt.step()
   with torch.no_grad():
    torch._foreach_lerp_(list(ema.parameters()),list(model.parameters()),.035 if e>0 else .1)
    for a,b in zip(ema.buffers(),model.buffers()):a.copy_(b)
   ls.append([l.item(),c.item(),r.item()])
  torch.save(ema.state_dict(),D/f'{key}{e+1}.pth')
  print(key,e+1,round(time.time()-t0,1),*np.mean(ls,axis=0).round(5),flush=True)
if __name__=='__main__':train_model(sys.argv[1],int(sys.argv[2]),*([int(os.getenv('QAT','1')),sys.argv[3]] if len(sys.argv)>3 else []))
