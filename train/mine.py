from pathlib import Path
import os
os.environ['THREADS']='1'
from quant import *
import ctypes as ct, cv2,multiprocessing as mp
cv2.setNumThreads(1)
out=Path(os.getenv('T6','/mnt/t6'))
pr=Path(os.getenv('PEOPLE_ROOT','/tmp/peopledata'))
lib=ct.CDLL(str(out/'grid.so'))
lib.extract.argtypes=[ct.c_void_p,ct.c_int,ct.c_int,ct.c_void_p,ct.c_int,ct.c_void_p]
base=unpack(Path(os.getenv('BASE_BIN','experiments/vision-3k-v5.bin')).read_bytes()[:2298])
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
  x=torch.cat([a,a.flip(2).index_select(3,torch.tensor(mirror))])
  x=((x.float()-net.shift)/net.scale).permute(0,3,1,2)
  z=net.conv[:-1](x)
  pred=net.conv[-1](z).permute(0,2,3,1)
  pred[1,:,:,1]*=-1
  p=((pred[0]+pred[1].flip(1))*.5).numpy()
  mid=z.permute(0,2,3,1).numpy()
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
   boxes.append(np.column_stack((x0,y0,bw,bh,b[:,0],np.full(len(b),s*12),(mid[0,cy,cx]+mid[1,cy,-1-cx])*.5)))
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
 with open(prefix+'.jsonl','w')as meta,open(prefix+'.patch','wb')as f,open(prefix+'.loc','wb')as of:
  for i,row in enumerate(r[j::n]):
   raw,ix,gs=runone(row,base)
   tar[i,:len(raw)]=raw
   meta.write(json.dumps(dict(row,count=len(raw)),separators=(',',':'))+'\n')
   if not os.getenv('NO_PATCH') and key in ['train5','crowd','neg6','train6'] and len(raw):
    # retain the most confusing windows and their local variants
    val=-1.2*np.log1p(np.arange(len(raw)))+rng.gumbel(size=len(raw))
    for g in row['gt']:
     cost=((raw[:,0]-g['x']-g['w']*.5)/g['h']*8)**2+((raw[:,1]-g['y']-g['h']*.5)/g['h']*6)**2+(np.log(raw[:,3]/g['h'])*3)**2
     val[cost.argmin()]+=4
    idx=np.argsort(-val)[:(14 if key=='neg6'else 28)]
    for a in idx:
     l,cy,cx=ix[a]
     s,img=gs[l]
     img[cy:cy+15,cx:cx+9].tofile(f)
    np.column_stack((np.full(len(idx),i),ix[idx],raw[idx,4])).astype('f').tofile(of)
   if not i%100:
    meta.flush();print(key,j,i,len(r[j::n]),round(time.time()-t,2),flush=True)
 tar.flush();Path(prefix+'.done').touch()
if __name__=='__main__':
 args=[(a.split(':')[0],j,int(a.split(':')[1]))for a in sys.argv[1:]for j in range(int(a.split(':')[1]))]
 with mp.get_context('fork').Pool(int(os.getenv('PROCS','4')))as pool:pool.map(worker,args,chunksize=1)
