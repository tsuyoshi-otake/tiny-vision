"""Audit both predictors on the exact same frames and summarize their measured costs."""
from pathlib import Path
import csv,sys,json,os,numpy as np
root=Path('results')
def read(name):return json.loads((root/(name+'.json')).read_text())
truth=root/'val8-boxes.json'
if '--extract' in sys.argv:
 rows=json.loads((Path(os.environ.get('PEOPLE_ROOT','/tmp/peopledata'))/'val8.json').read_text())
 truth.write_text(json.dumps([dict(key='val8'+r['name'],width=r['width'],height=r['height'],**{k:[[b[a] for a in 'xywh']for b in r[k]]for k in ('gt','ignore')})for r in rows],separators=(',',':')))
gt=json.loads(truth.read_text())
assert len(set(g['key'] for g in gt))==len(gt)==200
def iou(a,b):
 x,y,w,h=a[:4];u,v,s,t=b[:4]
 z=max(0,min(x+w,u+s)-max(x,u))*max(0,min(y+h,v+t)-max(y,v))
 return z/(w*h+s*t-z or 1)
def verify(pred,truth):
 assert pred['key']==truth['key'] and pred['n']==len(truth['gt'])
 seen=set();fp=0;ignored=0;prior=float('inf')
 for b in pred['boxes']:
  assert b[4]<=prior
  prior=b[4]
  u,j=max([(iou(g,b),i)for i,g in enumerate(truth['gt']) if i not in seen]+[(0,-1)])
  if u>=.50:seen.add(j)
  elif any(iou(g,b)>=.50 for g in truth['ignore']):ignored+=1
  else:fp+=1
 assert (len(seen),fp,ignored)==(pred['tp'],pred['fp'],pred['ignored'])
 assert 0<=pred['inter']<=pred['union']<=truth['width']*truth['height']
 return seen
stats=[];per=[]
for tag in ('v7','v8','yolo11'):
 result=read(tag+'-val8');rows=result['rows']
 matches=[verify(p,g)for p,g in zip(rows,gt,strict=True)]
 per.append(matches)
 n,tp,fp,ign,inter,union=[sum(r[k]for r in rows)for k in ('n','tp','fp','ignored','inter','union')]
 assert n==344
 scores=[tp/(tp+fp),tp/n,2*tp/(tp+fp+n),inter/union]
 np.testing.assert_allclose(scores,[result['metrics'][k]for k in ('precision','recall','F1','IoU')])
 if tag=='yolo11':
  info=result['info']
  size=info['file_bytes'];payload=info['initializer_bytes']
 else:
  blob=Path('ref/vision-3k-v7.bin' if tag=='v7' else 'release/vision-3k-v8.bin')
  size=blob.stat().st_size;payload=size
 timing=['','']
 if tag!='v7' and (root/(tag+'-timing.json')).is_file():
  speed=read(tag+'-timing')
  assert [r['key']for r in speed['rows']]==[g['key'] for g in gt[:30]]
  a=[r['ms'] for r in speed['rows']]
  timing=np.percentile(a,[50,95]).round(2).tolist()
 stats.append([tag,len(rows),n,tp,fp,n-tp,ign,*[round(v*100,4)for v in scores],size,payload,*timing])
 print(*stats[-1])
with (root/'comparison.csv').open('w')as f:
 writer=csv.writer(f);writer.writerow('tag images targets TP FP FN ignored precision recall F1 mask_IoU model_file_B parameters_or_initializers_B median_ms p95_ms'.split());writer.writerows(stats)
with (root/'val8-groups.csv').open('w')as f:
 w=csv.writer(f);w.writerow('group n hits_v7 hits_v8 hits_yolo11'.split())
 for group,fn in [('small',lambda r,b:b[3]<.25*r['height']),('other',lambda r,b:b[3]>=.25*r['height'])]:
  ix=[(j,i)for j,r in enumerate(gt)for i,b in enumerate(r['gt'])if fn(r,b)]
  w.writerow([group,len(ix),*[sum(i in ms[j]for j,i in ix)for ms in per]])
