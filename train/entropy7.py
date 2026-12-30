"""Lossless rANS encoding of the five kernels, followed by 16 or 12 bit affine coefficients."""
import sys,numpy as np
from pathlib import Path
L=1<<23
def encode(src,reduce=False):
 b=np.frombuffer(src[:1845],'u1')
 z=(np.unpackbits(b,bitorder='little')[:14760].reshape(-1,3)@[1,2,4]).astype(int)
 h=np.bincount(z,minlength=8)
 # Minimize self-information subject to 256 probability slots, minimum one per symbol.
 f=np.ones(8,int)
 for _ in range(248):f[np.argmax(h*np.log1p(1/f))]+=1
 start=np.cumsum(f)-f
 state=L
 stack=[]
 for x in z[::-1]:
  m=int(f[x])
  while state>=L*m:
   stack.append(state%256);state//=256
  state=state//m*256+int(start[x])+state%m
 aff=src[1845:2005]
 if reduce:
  a=np.frombuffer(aff,'<u2').astype('u4');w=(a+8)>>4
  aff=np.packbits(((w[:,None]>>np.arange(12))&1).ravel(),bitorder='little').tobytes()
 return f[:7].astype('u1').tobytes()+state.to_bytes(4,'little')+bytes(stack[::-1])+aff+src[-30:]
def decode(buf,reduce=False):
 f=list(buf[:7]);f.append(256-sum(f));start=np.cumsum(f)-f
 lut=[i for i,n in enumerate(f)for _ in range(n)]
 state=int.from_bytes(buf[7:11],'little');i=11;v=[]
 for j in range(4920):
  b=state%256
  m=lut[b]
  v.append(m)
  state=state//256*f[m]+b-int(start[m])
  while state<L:
   state=state*256+buf[i];i+=1
 assert state==L
 packed=np.packbits(((np.asarray(v)[:,None]>>np.arange(3))&1).ravel(),bitorder='little').tobytes()
 if reduce:
  a=np.frombuffer(buf[i:i+120],'u1');w=np.unpackbits(a,bitorder='little').reshape(-1,12)@(2**np.arange(12))
  aff=(w<<4).astype('<u2').tobytes();i+=120
 else:aff=buf[i:i+160];i+=160
 return packed+aff+buf[i:i+30]
if __name__=='__main__':
 for path in sys.argv[1:]:
  src=Path(path).read_bytes()[:2035]
  code=encode(src)
  assert decode(code)==src
  print(path,len(code),2035-len(code))
