"""Re-estimate folded BN statistics using stored quantized coefficients and training patches only."""
from packpair import *
@torch.no_grad()
def refit(key):
 m=Pair().to(memory_format=torch.channels_last)
 m.load_state_dict(torch.load(D/(key+'.pth'),weights_only=True))
 m.qat=True
 m.train()
 for l in m.bn:
  l.momentum=None
  l.reset_running_stats()
 sets=data(['dense'+k+'-0'for k in ('crowd','train5','train6','neg6')])
 if key.startswith('n'):sets+=data(['densetrain7nc-0'])
 for i,(u,v)in enumerate(sample(sets)):
  m(u)
  if i==69:break
 m.eval()
 b=pack(m)
 (D/(key+'r.bin')).write_bytes(b)
 print(key,len(b))
if __name__=='__main__':refit(sys.argv[1])
