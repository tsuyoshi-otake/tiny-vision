from score import *
def nearest(w,n):
 a=w.detach().flatten(1)
 ss=a.square().mean(1).sqrt().clamp(min=1e-8)
 levels=torch.linspace(.37,.99,32)*3/n
 step=ss[:,None,None]*levels[None,:,None]
 z=(a[:,None,:]/step).round().clamp(-n-1,n)
 er=(a[:,None,:]-z*step).square().sum(-1)
 return ss*levels[er.argmin(1)]
def start(net):
 return [nearest(net.conv[k].weight,n) for k,n in zip(range(0,13,3),[3]*4+[7])]
def packed(net,scales,out):
 arr=[];bn=[];sc=[];bb=[]
 for j in range(5):
  conv=net.conv[j*3]
  w=conv.weight.detach().numpy()
  d=scales[j].detach().numpy()
  b=7 if j==4 else 3
  z=np.rint(w/d[:,None,None,None]).clip(-b-1,b).astype('i1')
  if j<4:
   t=net.conv[j*3+1]; sd=t.weight.detach().numpy()/np.sqrt(t.running_var.numpy()+t.eps)
   bias=t.bias.detach().numpy()-t.running_mean.numpy()*sd
   bn.extend(zip(d*sd,bias))
   arr.append(z.reshape(-1))
  else:
   h=z.reshape(-1)
   sc=np.rint(np.log2(d)*16+128).clip(0,255).astype('u1')
   bb=np.rint(conv.bias.detach().numpy()*48).clip(-128,127).astype('i1')
 z=np.concatenate(arr)
 assert len(z)==5508
 pq=np.packbits(((z[:,None]>>np.arange(3))&1).ravel(),bitorder='little')
 blob=pq.tobytes()+np.array(bn,'<f2').tobytes()+((h[::2]&15)+((h[1::2]&15)<<4)).astype('u1').tobytes()+sc.tobytes()+bb.tobytes()
 assert len(blob)==2298
 out.write_bytes(blob)
 return unpack(blob)
def unpack(blob):
 model=Grid(12).eval()
 b=np.frombuffer(blob,'u1')
 z=np.unpackbits(b[:2066],bitorder='little')[:5508*3].reshape(-1,3)@[1,2,-4]
 bn=np.frombuffer(blob,'<f2',96,2066).reshape(48,2).astype('f')
 for j in range(4):
  w=model.conv[3*j].weight
  w.data.copy_(torch.from_numpy(z[:w.numel()].reshape(w.shape)))
  z=z[w.numel():]
  t=model.conv[3*j+1]
  t.weight.data.copy_(torch.from_numpy(bn[j*12:j*12+12,0]))
  t.bias.data.copy_(torch.from_numpy(bn[j*12:j*12+12,1]))
  t.eps=0
 h=np.stack([b[-40:-10]&15,b[-40:-10]>>4],1).reshape(5,12).astype('f')
 h[h>=8]-=16
 h*=np.exp2((b[-10:-5].astype('f')-128)/16)[:,None]
 model.conv[-1].weight.data.copy_(torch.from_numpy(h[:,:,None,None]))
 model.conv[-1].bias.data.copy_(torch.from_numpy(b[-5:].view('i1').astype('f')/48))
 return model.to(memory_format=torch.channels_last)
def qat(name,cname,epochs):
 d=data([k+'-'+str(i) for k in ['crowd','train5'] for i in range(3)])
 net=netload(name).train()
 scales=[nn.Parameter(u)for u in start(net)]
 opt=torch.optim.AdamW([dict(params=net.parameters()),dict(params=scales,weight_decay=0.)],lr=.0008,fused=True)
 ema=copy.deepcopy(net).eval()
 ampl=[u.detach().clone()for u in scales]
 for e in range(epochs):
  t=time.time()
  net.train()
  avg=[]
  opt.param_groups[0]['lr']=.0012*(.2+.8*math.cos(e/epochs*math.pi*.5))
  opt.param_groups[1]['lr']=opt.param_groups[0]['lr']*.25
  for i,(x,y) in enumerate(gen(d,160)):
   opt.zero_grad(set_to_none=True)
   u=(x.float()-net.shift)/net.scale
   u=u.permute(0,3,1,2)
   for j in range(5):
    k=3*j;n=3 if j<4 else 7
    step=scales[j][:,None,None,None]
    w=net.conv[k].weight/step
    clip=w.clamp(-n-1,n)
    tw=(clip+(clip.round()-clip).detach())*step
    u=F.conv2d(u,tw,net.conv[k].bias,dilation=net.conv[k].dilation)
    if j<4:u=F.silu(net.conv[k+1](u))
   l,c,r=loss(u.permute(0,2,3,1),y)
   l.backward();opt.step()
   with torch.no_grad():
    torch._foreach_lerp_(list(ema.parameters()),list(net.parameters()),.05)
    torch._foreach_lerp_(ampl,scales,.05)
    for a,b in zip(ema.buffers(),net.buffers()):a.copy_(b)
   avg.append([float(l.detach()),float(c),float(r)])
  print(e+1,round(time.time()-t,2),*np.mean(avg,axis=0).round(5),flush=True)
  torch.save((net.state_dict(),[s.detach() for s in scales]),root/f'{cname}{e+1}.train')
  packed(net,scales,root/f'{cname}{e+1}.bin')
  packed(ema,ampl,root/f'{cname}{e+1}m.bin')
def test(key):
 if (root/(key+'.bin')).exists():
  model=unpack((root/(key+'.bin')).read_bytes())
 else:
  net=netload(key);model=packed(net,start(net),root/(key+'ptq.bin'))
 for k in os.getenv('KEYS','dev4,dev').split(','):
  dd=apply(model,k)
  print(key,k,metrics(dd,rows(k)),flush=True)
  np.savez(root/(key+'q'+k+'.npz'),**{str(i):z for i,z in dd.items()})
if __name__=='__main__':
 if sys.argv[1]=='qat':qat(sys.argv[2],sys.argv[3],int(sys.argv[4]))
 else:
  for k in sys.argv[1:]:test(k)
