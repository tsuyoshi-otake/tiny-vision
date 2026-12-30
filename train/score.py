from fit import *
from collections import defaultdict
def netload(key):
 state=torch.load(root/f'{key}.pth',weights_only=True)
 model=Grid(len(state['conv.0.weight']))
 model.load_state_dict(state)
 return model.to(memory_format=torch.channels_last).eval()
def cache(key):
 k=key+'-0'
 meta=json.loads((root/(k+'.json')).read_text())
 fd=np.memmap(root/(k+'.bin'),'u1','c')
 j=0
 for r,u,v,s,x,y,gt,ig in meta:
  arr=fd[j:j+u*v*15].reshape(1,v,u,15)
  j+=u*v*15
  if u>=9 and v>=15:yield (r,u,v,s,x,y,gt,ig,arr)
def rows(key):
 def boxes(a,s,x,y):
  return np.array([[s*(i+x-3),s*(j+y-2),s*w,s*h]for i,j,w,h in a],float).reshape(-1,4)
 return {r:(boxes(gt,s,x,y),boxes(ig,s,x,y))for r,u,v,s,x,y,gt,ig,a in cache(key)}
@torch.no_grad()
def apply(model,key,flip=True,top=60):
 groups=defaultdict(list);preds=defaultdict(list)
 for m in cache(key):groups[((m[2]+15)//16*16,(m[1]+15)//16*16)].append(m)
 for (h,w),parts in groups.items():
  bsize=max(1,90000//(w*h))
  for j in range(0,len(parts),bsize):
   batch=parts[j:j+bsize]
   a=np.zeros((len(batch),h,w,15),'u1')
   for i,m in enumerate(batch):a[i,:m[2],:m[1]]=m[-1]
   x=torch.from_numpy(a)
   y=model(x)
   if flip:
    yy=model(x.flip(2).index_select(3,torch.tensor(mirror))).flip(2)
    yy[...,1]*=-1
    y=(y+yy)/2
   for (r,u,v,s,x0,y0,gt,ig,_),z in zip(batch,y.numpy()):
    z=z[:v-14,:u-8];q=z[...,0].ravel()
    sel=np.argpartition(-q,min(top,len(q)-1))[:top]
    b=z.reshape(-1,5)[sel]
    cy,cx=np.divmod(sel,u-8)
    bx=s*(cx+1.5+x0+b[:,1]);by=s*(cy+5.5+y0+b[:,2]*1.5)
    bh=s*12*np.exp(b[:,4].clip(-1.5,1.5)/4)
    bw=bh*.37*np.exp(b[:,3].clip(-1.35,1.35)/2.25)
    preds[r].append(np.stack([bx,by,bw,bh,b[:,0],np.full(len(bh),12*s)],axis=1))
 return {r:np.concatenate(p)for r,p in preds.items()}
def overlap(t,b):
 d=np.minimum((t[:,2:4]+b[2:4])*.5-np.abs(t[:,:2]-b[:2]),np.minimum(t[:,2:4],b[2:4])).clip(min=0)
 inter=d[:,0]*d[:,1]
 return inter/(b[2]*b[3]+t[:,2]*t[:,3]-inter+1e-7)
def pool(z,thr=.35,pow=4,beta=.1,limit=15,layer=0):
 z=z[z[:,4].argsort()[::-1][:350]]
 out=[]
 for i in range(limit):
  if len(z)==0:break
  b=z[0].copy()
  ov=overlap(z,b)
  w=np.exp((z[:,4]-b[4])*pow)*ov**3*(ov>.45)
  b[:4]=w@z[:,:4]/w.sum()
  b[4]+=beta*np.log(w.sum())
  out.append(b)
  z=z[overlap(z,b)<thr]
 return out
def metrics(data,ann,**kw):
 cnt=0;hits=[]
 for r,(gt,ig) in ann.items():
  cnt+=len(gt)
  gt=gt.copy()
  for b in sorted(pool(data[r],**kw),key=lambda t:-t[4]):
   u=overlap(gt,b)
   if len(u) and u.max()>=.5:
    gt[u.argmax(),:]=-1e8;hits.append((b[4],1))
   elif not np.any(overlap(ig,b)>=.5):hits.append((b[4],0))
 conf,yes=np.array(sorted(hits,reverse=True)).T
 tp=yes.cumsum();i=np.arange(1,len(tp)+1)
 f1=2*tp/(cnt+i)
 k=np.argmax(f1)
 ap=(np.maximum.accumulate((tp/i)[::-1])[::-1]*yes).sum()/cnt
 return np.round([100*f1[k],conf[k],tp[k],i[k]-tp[k],cnt,100*ap],4)
if __name__=='__main__':
 for v in sys.argv[1:]:
  net=netload(v);t=time.time()
  for key in os.environ.get('KEYS','dev4,dev').split(','):
   dd=apply(net,key,os.getenv('FLIP','1')=='1')
   ann=rows(key)
   print(v,key,metrics(dd,ann),'time',round(time.time()-t,2),flush=True)
   np.savez(root/(v+key+'.npz'),**{str(k):l for k,l in dd.items()})
