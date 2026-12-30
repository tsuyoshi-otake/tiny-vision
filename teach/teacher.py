"""Build new pseudolabels for the compact student with two flipped forward passes.
All teacher operations occur offline; no files in the inference bundle depend on ONNX."""
from pathlib import Path
from collections import defaultdict
import json,sys,os,hashlib,time,base64
import numpy as np,cv2,onnxruntime as rt
cv2.setNumThreads(1)
out=Path(os.environ.get('TEACH','/tmp/teach'))
pool=Path(os.environ.get('PEOPLE_ROOT','/tmp/peopledata'))
def write(p,v):
 t=p.with_suffix('.pending')
 t.write_text(json.dumps(v,separators=(',',':')))
 t.replace(p)
def split(sets):
 # 1 in 10 for final test. The next 1 in 25 is for tuning only.
 for k,test in [('newtest',lambda i:i%10==0),('dev',lambda i:i%25==1)]:
  write(out/(k+'.json'),[r for i,r in enumerate(sets) if test(i)])
 return [r for i,r in enumerate(sets) if i%10 and i%25!=1]
def net():
 filename=out/'u.onnx'
 assert hashlib.sha256(filename.read_bytes()).hexdigest()=='9373c971598d799b54e6911e5a665b99653eb0be611471c28ae9dc3676a6a995'
 cfg=rt.SessionOptions();cfg.intra_op_num_threads=1;cfg.inter_op_num_threads=1
 return rt.InferenceSession(str(filename),cfg,providers=['CPUExecutionProvider'])
# 18 regions, 3 x 6 slots. Padding makes it less likely a box crosses a tile boundary.
def load(row):
 p=cv2.imread(row['file'],cv2.IMREAD_COLOR|cv2.IMREAD_IGNORE_ORIENTATION)
 assert p is not None
 for g in row['gt']:
  x,y,w,h=(g[k] for k in ('x','y','w','h'))
  s=128/h
  ax=x+w/2;ay=y+h/2
  m=np.array([[s,0,53-ax*s],[0,s,80-ay*s]],np.float32)
  v=cv2.warpAffine(p,m,(106,160),borderMode=cv2.BORDER_REPLICATE)
  v[[0,1,-2,-1]]=114;v[:,[0,1,-2,-1]]=114
  xx=np.clip(np.floor(ax+((np.arange(32)+.5)-16)*h/64).astype(int),0,p.shape[1]-1)
  yy=np.clip(np.floor(y+(np.arange(64)+.5)*h/64).astype(int),0,p.shape[0]-1)
  sample=p[yy[:,None],xx,::-1].copy()
  truth=None
  if 'polys' in g:
   a=np.zeros(p.shape[:2],'uint8')
   for ps in g['polys']:cv2.fillPoly(a,[np.rint(ps).astype(np.int32)],1)
   truth=a[yy[:,None],xx]
  yield row['name'],g,v,sample,truth
def infer(model,tiles,flip):
 src=np.full((480,640,3),114,'uint8')
 for i,(_,g,v,*_) in enumerate(tiles):
  y=i//6*160;x=2+(i%6)*106
  src[y:y+160,x:x+106]=v[:,::-1] if flip else v
 a,b=model.run(None,{'images':np.ascontiguousarray(src[None,:,:,::-1].transpose(0,3,1,2),np.float32)/255})
 pred=a[0].T;pred=pred[pred[:,4]>.14]
 xy0=pred[:,:2]-pred[:,2:4]/2;xy1=pred[:,:2]+pred[:,2:4]/2
 results=[]
 for i,(_,g,v,*_) in enumerate(tiles):
  x=55+(i%6)*106;y=i//6*160+80
  ref=np.array([min(95,g['w']/g['h']*128),128])
  size=np.maximum(0,np.minimum(xy1,[x,y]+ref/2)-np.maximum(xy0,[x,y]-ref/2))
  inter=np.prod(size,axis=1)
  ious=inter/(np.prod(ref)+pred[:,2]*pred[:,3]-inter)
  if not len(ious):results.append(None);continue
  best=np.argmax(ious*pred[:,4]**.38)
  if ious[best]<.42:results.append(None);continue
  logits=(pred[best,84:]@b[0].reshape(32,-1)).reshape(120,160)
  tx=((x+2*np.arange(32)+1-32)/4-.5).astype(np.float32)
  ty=((y+2*np.arange(64)+1-64)/4-.5).astype(np.float32)
  mask=cv2.remap(logits,*np.meshgrid(tx,ty),cv2.INTER_LINEAR)
  results.append((mask[:,::-1] if flip else mask,float(pred[best,4]),float(ious[best])))
 return results
def iou(a,b):return np.sum(a&b)/max(1,np.sum(a|b))
def annotate(model,tiles):
 z=infer(model,tiles,False);r=infer(model,tiles,True)
 for (name,g,_,pix,truth),l,t in zip(tiles,z,r):
  if l is None or t is None:continue
  flip=iou(l[0]>0,t[0]>0)
  conf=(l[1]+t[1])*.5;overlap=(l[2]+t[2])*.5
  if flip<.65 or conf<.37 or overlap<.57:continue
  margin=(l[0]+t[0])/2
  pred=margin>0
  if not .15<pred.mean()<.86:continue
  if truth is not None:
   agreement=iou(pred,truth.astype(bool))
   if agreement<.52:continue
   # Trust the polygon near uncertain edges. Let strong, consistent network responses
   # fill small occluded holes and trim coarse polygon corners.
   pred=(margin+1.35*(2*truth.astype(float)-1))>0
  else:agreement=None
  if not .13<pred.mean()<.89:continue
  weight=.50*conf+.30*overlap+.20*flip
  yield name,g,dict(conf=round(conf,4),box_iou=round(overlap,4),flip_iou=round(float(flip),4),polygon_iou=None if agreement is None else round(float(agreement),4)),np.dstack([pix,pred.astype('uint8')]),weight
def run(rows,kind,model):
 lookup={r['name']:r for r in rows};records={};start=time.time();tiles=[]
 def finish(group):
  for name,g,info,pix,weight in annotate(model,group):
   key=(lookup[name].get('seq','coco'),g['id'])
   if key not in records or weight>records[key][0]:records[key]=weight,name,g,info,pix
 for i,row in enumerate(rows):
  for sample in load(row):
   tiles.append(sample)
   if len(tiles)==18:finish(tiles);tiles=[]
  if i%100==99:print(kind,i+1,len(records),'t',round(time.time()-start),flush=True)
 if tiles:finish(tiles)
 ub=defaultdict(list)
 buf=open(out/(kind+'.mask.tmp'),'wb')
 for weight,name,g,info,pix in records.values():
  packed=base64.b64encode(np.packbits(pix[:,:,3]).tobytes()).decode('ascii')
  ub[name].append({**{k:g[k] for k in ['x','y','w','h','id']},**info,'bits':packed})
  buf.write(pix.tobytes())
 buf.close()
 # entries written in record order for mask. Reorder labels by scene only for HOG.
 result=[]
 for name,gt in ub.items():
  row=lookup[name]
  keys={t['id'] for t in gt}
  ignored=row.get('ignore',[])
  if kind.startswith('coco'):ignored=ignored+[{k:b[k] for k in ['x','y','w','h']} for b in row['gt'] if b['id'] not in keys]
  result.append(dict(name=name,file=row['file'],gt=gt,ignore=ignored))
 write(out/(kind+'.json'),result)
 (out/(kind+'.mask.tmp')).replace(out/(kind+'.mask'))
 print('SUMMARY',kind,len(rows),sum(len(r['gt']) for r in rows),len(result),len(records),round(time.time()-start,1),flush=True)
if __name__=='__main__':
 kind=sys.argv[1]
 if kind=='mot':source=json.loads((out/'mot_source.json').read_text())
 else:
  source=split(json.loads((pool/'set.json').read_text()))
  if kind=='split':sys.exit(0)
  if len(sys.argv)>2:source=source[:int(sys.argv[2])]
 run(source,kind,net())
