"""Fit the 120 or 240 byte reranker to candidates from mine.py and postfeat.cjs.
No development annotations are read before serializing the trained model.
"""
from pathlib import Path
import os,json
for k in ('OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','OMP_NUM_THREADS'): os.environ[k]='1'
import numpy as np
from scipy.special import expit
d=Path(os.getenv('T6','/mnt/t6'))
out=Path(os.getenv('POST_FEATURES',str(d)))
def source(key):
 return np.fromfile(out/(key+'.feat'),dtype='<f4').reshape(-1,120)
def dataset():
 groups=[]
 for key in ('train5','crowd','train6','neg6'):
  for part in range(3):
   x=source(f'{key}-{part}')
   keep=(x[:,3]<.5)|(x[:,2]>=.5)
   groups.append((x[keep],np.full(keep.sum(),.15 if key=='neg6' else 1.,dtype='f')))
 rows=np.concatenate([r for r,_ in groups])
 weights=np.concatenate([w for _,w in groups])
 return rows[:,8:],(rows[:,2]>=.5).astype('f'),weights

def choose(n):
 return np.arange(108)

# Quantize each unit with a covariance-weighted approximation to the
# pre-activation error. All normalization is folded into scales and biases.
def approx(X,w):
 c=X.shape[1]
 H=X.T@X/len(X)+np.eye(c)*.002
 best=None
 for s in np.linspace(.55,1.1,12)*max(abs(w))/7:
  v=w/s
  q=np.clip(np.rint(v),-8,7)
  for j in range(6):
   for i in range(c):
    q[i]=max(-8,min(7,round(q[i]+H[i]@(v-q)/H[i,i])))
  cost=(w-q*s)@H@(w-q*s)
  if best is None or cost<best[0]:best=cost,q,s
 _,q,s=best
 return q.astype('i1'),np.float16(s)
def pack(x,mu,W,b,V):
 blob=bytearray()
 for v,bias,k in zip(W.T,b,V):
  q,s=approx(x,v)
  blob.extend(((q[::2]&15)|((q[1::2]&15)<<4)).astype('u1').tobytes())
  blob.extend(np.array([s,bias-mu@(q.astype('f')*s),k],'<f2').tobytes())
 assert len(blob)==60*len(V)
 return bytes(blob)
def inference(blob,n,x):
 a=0
 for i in range(n):
  z=blob[i*(len(blob)//n):(i+1)*(len(blob)//n)]
  s,b,v=np.frombuffer(z[-6:],'<f2').astype('f')
  t=np.frombuffer(z[:-6],'u1')
  q=np.stack([t&15,t>>4],1).ravel().astype('f')
  q[q>=8]-=16
  a+=np.tanh(x[:,choose(n)]@q*s+b)*v
 return a
def learn(X,y,w,n=2,seed=2026,epochs=24):
 x=X[:,choose(n)].copy()
 mu=x.mean(0);std=np.maximum(x.std(0),.2)
 x-=mu;x/=std
 rng=np.random.default_rng(seed)
 k=x.shape[1]
 W=rng.normal(size=(k,n)).astype('f')*.03;b=np.zeros(n,'f')
 V=np.where(np.arange(n)%2,1.,-1.).astype('f')*1.5
 off=np.array([-2.],'f')
 ps=[W,b,V,off]
 mom=[np.zeros_like(x)for x in ps];sq=[p.copy()for p in mom];step=0
 for epoch in range(epochs):
  idx=rng.permutation(len(x))
  for j in range(0,len(x),512):
   i=idx[j:j+512]
   a=x[i]
   h=np.tanh(a@W+b)
   z=h@V+off
   g=(expit(z)-y[i])*w[i]/len(i)
   u=g[:,None]*V*(1-h*h)
   grad=[a.T@u+.0008*W,u.sum(0),g@h+.0001*V,g.sum()]
   step+=1
   for p,r,v,d in zip(ps,mom,sq,grad):
     r*=.9;r+=d*.1;v*=.999;v+=d*d*.001
     p-=.006/(1+epoch/15)*r/(1-.9**step)/(np.sqrt(v/(1-.999**step))+1e-8)
 return pack(x*std,mu,W/std[:,None],b,V)

# Threshold absorbs the final intercept. This evaluation uses development only.
def validate(blob,keys,threshold):
 n=tp=fp=0
 for key in keys:
  rows=source(key+'-0')
  anns=[json.loads(s) for s in (d/(key+'-0.jsonl')).read_text().splitlines()]
  score=inference(blob,len(blob)//60,rows[:,8:])
  seen=set();nt=sum(len(a['gt']) for a in anns);ntp=nfp=0
  for i in np.argsort(-score):
   if score[i]<threshold:break
   j=int(rows[i,0])
   a=anns[j]
   x,y,w,h=rows[i,4:8].astype('d')
   match=-1;best=.5
   for k,g in enumerate(a['gt']):
    if (j,k) in seen:continue
    iw=max(0,min(x+w,g['x']+g['w'])-max(x,g['x']))
    ih=max(0,min(y+h,g['y']+g['h'])-max(y,g['y']))
    iou=iw*ih/(w*h+g['w']*g['h']-iw*ih)
    if iou>=best:match=k;best=iou
   if match>=0:seen.add((j,match));ntp+=1
   elif rows[i,3]<.5:nfp+=1
  print(key,'GT',nt,'TP',ntp,'FP',nfp,'F1',round(200*ntp/(nt+ntp+nfp or 1),3) if nt else '-')
  n+=nt;tp+=ntp;fp+=nfp
  if key in ('dev5','bgdev6'):print('through',key,round(200*tp/(n+tp+fp),3))

if __name__=='__main__':
 x,y,w=dataset()
 print('fit candidates',len(y),'positive',int(y.sum()))
 blob=learn(x,y,w,n=int(os.getenv('UNITS','2')))
 (out/os.getenv('POST_NAME','post.bin')).write_bytes(blob)
 validate(blob,['dev4','dev','dev5','bgdev6'],float(os.getenv('POST_THRESHOLD','.8')))
