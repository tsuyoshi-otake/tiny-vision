"""Rasterize only the held-out reference annotations. Never used for fitting."""
import numpy as np,cv2,json,os
from pathlib import Path
base=Path(os.getenv('TEACH','/tmp/teach'))
old=Path(os.getenv('WORK','/tmp/ped'))
folder=base/'eval';folder.mkdir(exist_ok=True)
new=Path(os.getenv('PEOPLE_ROOT','/tmp/peopledata'))/'check8.json'
rows={name:json.loads((new.parent/(name+'.json')).read_text()) for name in ('check8','val8') if (new.parent/(name+'.json')).is_file()}
for k,frames in rows.items():
 summary=[]
 for row in frames:
  key=row['name']; name=k+key
  if 'mask' in row:
   truth=cv2.imread(row['mask'],cv2.IMREAD_UNCHANGED)
   assert truth.ndim==2
  else:
   h,w=cv2.imread(row['file'],cv2.IMREAD_COLOR|cv2.IMREAD_IGNORE_ORIENTATION).shape[:2]
   truth=np.zeros((h,w),dtype=np.uint8)
   for b in row.get('ignore',[]):
    x,y,bw,bh=[b[j] for j in ['x','y','w','h']]
    truth[max(0,int(y)):int(y+bh+1),max(0,int(x)):int(x+bw+1)]=255
  obj=[];supp=[]
  for j,b in enumerate(row['gt']):
   y,x,hh,ww=b['y'],b['x'],b['h'],b['w']
   if 'mask' in row: inst=(truth==b['id'])
   else:
    inst=np.zeros_like(truth)
    for poly in b.get('polys',[b['poly']]):
     cv2.fillPoly(inst,[np.rint(poly).astype(np.int32)],1)
    truth[inst==1]=1
   xx=np.clip(np.floor(x+ww/2+((np.arange(32)+.5)-16)*hh/64).astype(int),0,truth.shape[1]-1)
   yy=np.clip(np.floor(y+(np.arange(64)+.5)*hh/64).astype(int),0,truth.shape[0]-1)
   supp.append(inst[yy[:,None],xx])
   obj.append(dict(x=x,y=y,w=ww,h=hh))
  with (folder/(name+'.raw')).open('wb') as f:
   f.write(truth.astype(np.uint8).tobytes())
   f.write(np.stack(supp).astype(np.uint8).tobytes())
  summary.append({'key':name,'file':row['file'],'gt':obj,'width':row['width'],'height':row['height'],'ignore':row.get('ignore',[])})
 (folder/(k+'.json')).write_text(json.dumps(summary))
 print(k,len(frames),sum(len(s['gt']) for s in frames))
