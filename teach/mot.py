"""Choose up to two well-separated candidate crops per pedestrian trajectory.
Only use the train data. A separate pass ranks them; 1 annotation per ID at most."""
from pathlib import Path
import numpy as np, cv2, json,os,zipfile
from collections import defaultdict
cv2.setNumThreads(1)
root=Path(os.getenv('TEACH','/tmp/teach'))
def sources():
 for file in sorted((root/'src').glob('MOT*.webm')):
  key=file.stem
  if key in ['MOT17-09','MOT17-11']:continue
  zf=zipfile.ZipFile(root/(key[:5]+'labels.zip'))
  folder=('train/'+key+'-FRCNN' if '17' in key else 'MOT20Labels/train/'+key)
  header=dict(t.split('=') for t in zf.read(folder+'/seqinfo.ini').decode().splitlines() if '=' in t)
  cap=cv2.VideoCapture(str(file))
  w=int(cap.get(3));h=int(cap.get(4)); sx=w/int(header['imWidth']);sy=h/int(header['imHeight'])
  cand=defaultdict(list);ann=defaultdict(list)
  with zf.open(folder+'/gt/gt.txt') as fp:
   for line in fp:
    f,tid,x,y,ww,hh,d,c,vis=map(float,line.split(b',')[:9])
    f=int(f)-1
    if f%7:continue
    x=(x-1)*sx;y=(y-1)*sy;ww*=sx;hh*=sy
    box=dict(x=round(x,2),y=round(y,2),w=round(ww,2),h=round(hh,2),id=int(tid))
    ann[f].append(box)
    if d!=1 or c!=1 or vis<.67 or hh<43 or ww/hh<.17 or ww/hh>.77 or y<0 or x<0 or x+ww>w or y+hh>h:continue
    score=vis+.24*min(1,hh/135)+.06*(1-min(1,abs(ww/hh-.38)*3))
    cand[tid].append((score,f,box))
  selected=defaultdict(list)
  usage=defaultdict(int)
  for tid in sorted(cand,key=lambda k:len(cand[k])):
   choices=cand[tid]
   for _ in range(2):
    if not choices:break
    score,f,b=max(choices,key=lambda a:a[0]+min(.085,.013*usage[a[1]]))
    usage[f]+=1
    selected[f].append(b);choices=[x for x in choices if abs(x[1]-f)>70]
  print(key,len(cand),len(selected),sum(usage.values()),flush=True)
  for f in range(int(header['seqLength'])):
   if not cap.grab():break
   if f not in selected:continue
   ok,p=cap.retrieve()
   if not ok:continue
   name=key+'-'+str(f)
   dest=root/'frames'/(name+'.png')
   cv2.imwrite(str(dest),p,[cv2.IMWRITE_PNG_COMPRESSION,1])
   yield dict(file=str(dest),name=name,seq=key,frame=f,gt=selected[f],ignore=ann[f])
  cap.release()
if __name__=='__main__':
 (root/'frames').mkdir(exist_ok=True)
 data=[]
 for row in sources():
  data.append(row)
  if len(data)%100==0:(root/'mot_temp.json').write_text(json.dumps(data))
 (root/'mot_source.json').write_text(json.dumps(data))
