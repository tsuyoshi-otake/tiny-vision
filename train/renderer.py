"""Dense v7 candidates. Same geometry as v6, only one convolution pass."""
from pathlib import Path
import os
os.environ['THREADS']='1'
from packpair import *
import ctypes as ct, cv2,multiprocessing as mp
cv2.setNumThreads(1)
out=Path(os.getenv('T6','/mnt/t6'))
pr=Path(os.getenv('PEOPLE_ROOT','/tmp/peopledata'))
lib=ct.CDLL(str(out/'grid.so'))
lib.extract.argtypes=[ct.c_void_p,ct.c_int,ct.c_int,ct.c_void_p,ct.c_int,ct.c_void_p]
base=recover(Path(os.environ['BASE_BIN']).read_bytes())
def get(key):
 rows=json.loads((Path(os.getenv('TEACH','/tmp/teach'))/'dev.json' if key=='dev' else pr/(('set'if key=='crowd'else key)+'.json')).read_text())
 if key=='crowd':rows=[r for i,r in enumerate(rows)if i%10 and i%25!=1]
 def box(g):return {k:g[k]for k in 'xywh'}
 return [dict(file=r['file'],id=r['id'],width=r['width'],height=r['height'],gt=list(map(box,r['gt'])),ignore=list(map(box,r.get('ignore',[]))))for r in rows]
def grid(row):
 b=cv2.imread(row['file'],cv2.IMREAD_COLOR|cv2.IMREAD_IGNORE_ORIENTATION)
 im=cv2.cvtColor(b,cv2.COLOR_BGR2RGB)
 h,w=im.shape[:2];assert (h,w)==(row['height'],row['width'])
 ss=[];s=6.
 while s<h/9.6:
  ss.append(s);s*=1.18
 ss=np.array(ss,'d')
 dims=[(math.ceil(w/s)+6,math.ceil(h/s)+4)for s in ss]
 z=np.empty(sum(u*v for u,v in dims)*15,'u1')
 lib.extract(im.ctypes.data,w,h,ss.ctypes.data,len(ss),z.ctypes.data)
 k=0
 for s,(u,v)in zip(ss,dims):
  if u>=9 and v>=15:yield s,z[k:k+u*v*15].reshape(v,u,15)
  k+=u*v*15
@torch.no_grad()
def runone(row,net):
 gs=list(grid(row))
 if not gs:return np.empty((0,18),'f'),[],[]
 feats=[];boxes=[];ix=[]
 # Concatenate all small scales vertically with 15-cell guard by cropping outputs.
 batches=defaultdict(list)
 for l,(s,img) in enumerate(gs):batches[(img.shape[1]+15)//16*16].append((l,s,img))
 for w,rows in batches.items():
  mat=np.zeros((1,sum(len(a)for _,_,a in rows),w,15),'u1')
  y=0
  for l,s,img in rows:
   v,u=img.shape[:2]
   mat[0,y:y+v,:u]=img;y+=v
  a=torch.from_numpy(mat)
  pred,z=net(a,features=True)
  p=pred[0].numpy()
  mid=torch.cat([.5*(z[...,0:8]+z[...,8:]),.5*(z[...,0:4]-z[...,8:12]).abs()],dim=-1)[0].numpy()
  y=0
  for l,s,a in rows:
   v,u=a.shape[:2]
   q=p[y:y+v-14,:u-8,0].ravel()
   ids=np.argpartition(-q,min(len(q)-1,60))[:60]
   iy,cx=np.divmod(ids,u-8)
   cy=iy+y
   b=p[cy,cx]
   x0=s*(cx+1.5+b[:,1]);y0=s*(iy+5.5+1.5*b[:,2])
   bh=12*s*np.exp(b[:,4].clip(-1.5,1.5)/4)
   bw=bh*.37*np.exp(b[:,3].clip(-1.35,1.35)/2.25)
   boxes.append(np.column_stack((x0,y0,bw,bh,b[:,0],np.full(len(b),s*12),mid[cy,cx])))
   ix.append(np.column_stack((np.full(len(b),l),iy,cx)))
   y+=v
 z=np.concatenate(boxes).astype('f')
 idx=np.argsort(-z[:,4])[:350]
 return z[idx],np.concatenate(ix)[idx],gs
def worker(args):
 if (out/(args[0]+'-'+str(args[1])+'.done')).exists():return
 key,j,n=args
 r=get(key)
 prefix=str(out/f'{key}-{j}')
 tar=np.memmap(prefix+'.raw','f','w+',shape=((len(r)+n-1-j)//n,350,18))
 rng=np.random.default_rng(182+j)
 t=time.time()
 with open(prefix+'.jsonl','w')as meta:
  for i,row in enumerate(r[j::n]):
   raw,ix,gs=runone(row,base)
   tar[i,:len(raw)]=raw
   meta.write(json.dumps(dict(row,count=len(raw)),separators=(',',':'))+'\n')
   if not i%100:
    meta.flush();print(key,j,i,len(r[j::n]),round(time.time()-t,2),flush=True)
 tar.flush();Path(prefix+'.done').touch()
if __name__=='__main__':
 args=[(a.split(':')[0],j,int(a.split(':')[1]))for a in sys.argv[1:]for j in range(int(a.split(':')[1]))]
 with mp.get_context('fork').Pool(int(os.getenv('PROCS','4')))as pool:pool.map(worker,args,chunksize=1)
