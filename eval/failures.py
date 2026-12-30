"""Describe misses with respect to the fixed one-to-one matching, without modifying any predictions."""
import csv,json
from pathlib import Path
p=Path('results')
truth=json.loads((p/'check8-boxes.json').read_text())
def iou(a,b):
 x,y,w,h=a[:4];u,v,s,t=b[:4]
 z=max(0,min(x+w,u+s)-max(x,u))*max(0,min(y+h,v+t)-max(y,v))
 return z/(w*h+s*t-z)
with (p/'failures.csv').open('w') as f:
 out=csv.writer(f);out.writerow('variant group gt matched miss_best_30_to_50 miss_best_under_30 miss_other_match miss_zero_overlap'.split())
 for version in ('v7','v8','strict'):
  preds=json.loads((p/(version+'-check8.json')).read_text())['rows']
  groups={k:[] for k in ('all','small_or_upper','others','one','multiple')}
  for a,b in zip(truth,preds,strict=True):
   seen=set()
   assert a['key']==b['key']
   for z in b['boxes']:
    u,i=max([(iou(z,g),i)for i,g in enumerate(a['gt'])if i not in seen]+[(0,-1)])
    if u>=.5:seen.add(i)
   assert len(seen)==b['tp']
   for i,(x,y,w,h)in enumerate(a['gt']):
    o=max((iou(z,(x,y,w,h))for z in b['boxes']),default=0)
    k='small_or_upper' if h<a['height']/4 or y+h/2<.4*a['height'] else 'others'
    for group in ['all',k,'one' if len(a['gt'])==1 else 'multiple']:
     groups[group].append(0 if i in seen else 3 if o>=.5 else 1 if o>=.3 else 2 if o>0 else 4)
  for k,rows in groups.items():out.writerow([version,k,len(rows),rows.count(0),rows.count(1),rows.count(2)+rows.count(4),rows.count(3),rows.count(4)])
