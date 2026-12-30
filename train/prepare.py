import os,json,sys,numpy as np
from pathlib import Path
root=Path(os.environ.get('T5','/mnt/t5'))
def prepare(key):
 r=json.loads((root/(key+'.json')).read_text())
 y,x=np.mgrid[7.5:18,4.5:15].astype('f')
 dims=len(r),11,11
 t=np.zeros((*dims,6),'f');t[...,5]=1
 for part in [7,6]:
  cells=[(i,b) for i,a in enumerate(r) for b in a[part] if 5<b[3]<22 and b[2]>0 and 1<b[0]<18 and 2<b[1]<23]
  if not cells:continue
  ids,bx=zip(*cells)
  ids=np.array(ids)
  d=np.array(bx,'f')
  dx=(d[:,0,None,None]-x)
  dy=(d[:,1,None,None]-y)
  ls=np.log(d[:,3,None,None]/12)
  ar=np.log(d[:,2,None,None]/d[:,3,None,None]/.37)
  cost=(dx/1.4)**2+(dy/2)**2+(ls/.35)**2
  if part==7:
   np.minimum.at(t[...,5],ids,(cost>1.6).astype('f'))
   continue
  rank=np.zeros(len(ids),'i')
  rank[1:]=np.cumsum(np.diff(ids)!=0)
  start=np.flatnonzero(np.r_[True,np.diff(ids)!=0])
  order=np.arange(len(ids))-start[rank]
  for n in range(order.max()+1):
   g=np.where(order==n)[0];ii=ids[g]
   c=cost[g]
   quality=np.exp(-c*1.25)
   keep=(c<1.75)&(quality>t[ii,:,:,0])
   for k,v in enumerate([quality,dx[g],dy[g]/1.5,np.broadcast_to(ar[g]*2.25,c.shape),np.broadcast_to(ls[g]*4,c.shape),np.ones_like(c)]):
    t[ii,:,:,k]=np.where(keep,v,t[ii,:,:,k])
 print(key,len(t),t[:,:,:,0].mean(),flush=True)
 t.astype('e').tofile(root/(key+'.lab'))
if __name__=='__main__':
 for k in sys.argv[1:]:prepare(k)
