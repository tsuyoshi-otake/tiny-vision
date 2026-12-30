"""Continue training a reflection-paired detector on a broader mix of patches."""
from packpair import *
def dataset(name):
 x=np.memmap(root/('part-'+name+'.bin'),'u1','c').reshape(-1,21,15,15)
 y=np.memmap(root/('part-'+name+'.lab'),'e','c').reshape(-1,7,7,6)
 assert len(x)==len(y) and len(x)>0
 return torch.from_numpy(x),torch.from_numpy(y)
def minibatch(ds):
 sz=[28,32,12,17,43,60]
 for j in range(int(os.getenv('BATCHES','162'))):
  parts=[(x[ix],y[ix])for (x,y),n in zip(ds,sz)for ix in [torch.randint(len(x),(n,))]]
  x,y=torch.cat([u for u,v in parts]),torch.cat([v for u,v in parts]).float()
  if torch.rand(())<.5:
   x=x.flip(2).index_select(3,torch.tensor(mirror));y=y.flip(2);y[...,1]*=-1
  yield x,y
def objective(pred,t):
 prob=pred[...,0].sigmoid()
 goal=t[...,0].pow(.65)
 weight=(.08+(prob-goal).abs()**2)*t[...,5]
 cl=F.binary_cross_entropy_with_logits(pred[...,0],goal,reduction='none')*weight
 reg=F.smooth_l1_loss(pred[...,1:],t[...,1:5],reduction='none',beta=.5)
 count=goal.sum().clamp(min=1)
 r=(reg.sum(-1)*goal).sum()/count
 c=cl.sum()/count
 return c+.14*r,c.detach(),r.detach()
def train8(name,epochs,source,lr,qat):
 ds=[dataset(k)for k in ['crowd','train5','train6','neg6','train7nc','train8nc']]
 print('patches',[len(x)for x,y in ds],flush=True)
 model=Pair().to(memory_format=torch.channels_last)
 model.load_state_dict(torch.load(D/(source+'.pth'),weights_only=True))
 if qat:model.initquant()
 ema=copy.deepcopy(model).eval()
 opt=torch.optim.AdamW([dict(params=[p for n,p in model.named_parameters() if not n.startswith('steps.')]),dict(params=model.steps,weight_decay=0.)],lr=lr,fused=True)
 for e in range(epochs):
  t0=time.time();ls=[]
  opt.param_groups[0]['lr']=lr*(.12+.88*math.cos(math.pi*.5*max(0,(e/epochs-.18)/.82))**2)
  opt.param_groups[1]['lr']=.13*opt.param_groups[0]['lr']
  for u,v in minibatch(ds):
   opt.zero_grad(set_to_none=True)
   l,c,r=objective(model(u),v)
   l.backward();opt.step()
   with torch.no_grad():
    torch._foreach_lerp_(list(ema.parameters()),list(model.parameters()),.024 if e>0 else .1)
    for a,b in zip(ema.buffers(),model.buffers()):
     if a.dtype==torch.float32:a.lerp_(b,.08)
     else:a.copy_(b)
   ls.append([l.item(),c.item(),r.item()])
  torch.save(ema.state_dict(),D/f'{name}{e+1}.pth')
  if qat:(D/f'{name}{e+1}.bin').write_bytes(pack(ema))
  print(name,e+1,round(time.time()-t0,1),*np.mean(ls,axis=0).round(5),len(pack(ema)) if qat else '-',flush=True)
if __name__=='__main__':train8(sys.argv[1],int(sys.argv[2]),sys.argv[3],float(sys.argv[4]),int(sys.argv[5]))
