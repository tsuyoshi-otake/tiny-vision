"""3-bit signed reflection-pair kernels, FP16 affine, 4-bit signed regression head."""
from pair import *
from entropy7 import encode,decode
def pack(m):
 z=[];aff=[]
 for j,u in enumerate([*m.k,m.last]):
  step=m.steps[j].detach().numpy()
  k=3 if j<5 else 7
  a=np.rint(u.weight.detach().numpy()/step[:,None,None,None]).clip(-k-1,k).astype('i1')
  if j<5:
   z.extend(a.ravel()&7)
   t=m.bn[j]
   sd=t.weight.detach().numpy()/np.sqrt(t.running_var.numpy()+t.eps)
   bias=t.bias.detach().numpy()-t.running_mean.numpy()*sd
   aff.extend(np.column_stack([step*sd,bias]).ravel())
  else:
   hd=(a.ravel()&15).astype('u1')
   scale=np.rint(128+16*np.log2(step)).clip(0,255).astype('u1')
   b=np.rint(u.bias.detach().numpy()*48).clip(-128,127).astype('i1')
   b[1]=0
 assert len(z)==4920 and len(aff)==80
 bits=np.packbits(((np.asarray(z)[:,None]>>np.arange(3))&1).ravel(),bitorder='little')
 raw=bits.tobytes()+np.array(aff,'<f2').tobytes()+(hd[::2]|(hd[1::2]<<4)).tobytes()+scale.tobytes()+b.tobytes()
 out=encode(raw)
 assert len(raw)==2035 and decode(out)==raw
 return out
def recover(buf):
 model=Pair().to(memory_format=torch.channels_last).eval()
 q=decode(buf)
 p=np.frombuffer(q,'u1')
 a=np.unpackbits(p[:1845],bitorder='little').reshape(-1,3)@[1,2,-4]
 affine=np.frombuffer(q,'<f2',80,1845).reshape(-1,8,2).astype('f')
 for j,(layer,bn) in enumerate(zip(model.k,model.bn)):
  u=layer.weight
  u.data.copy_(torch.from_numpy(a[:u.numel()].reshape(u.shape)))
  a=a[u.numel():]
  bn.weight.data.copy_(torch.from_numpy(affine[j,:,0]))
  bn.bias.data.copy_(torch.from_numpy(affine[j,:,1]))
  bn.eps=0
 h=np.stack([p[-30:-10]&15,p[-30:-10]>>4],axis=-1).reshape(5,8).astype('f')
 h[h>=8]-=16
 h*=np.exp2((p[-10:-5].astype('f')-128)/16)[:,None]
 model.last.weight.data.copy_(torch.from_numpy(h[:,:,None,None]))
 model.last.bias.data.copy_(torch.from_numpy(p[-5:].view('i1').astype('f')/48))
 return model
if __name__=='__main__':
 for key in sys.argv[1:]:
  m=Pair().to(memory_format=torch.channels_last)
  m.load_state_dict(torch.load(D/(key+'.pth'),weights_only=True))
  if bool((m.steps[0]==1).all()):m.initquant()
  a=pack(m)
  (D/(key+'.bin')).write_bytes(a)
  print(key,len(a),2298-len(a))
