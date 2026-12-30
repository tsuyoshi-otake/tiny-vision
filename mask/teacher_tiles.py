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
