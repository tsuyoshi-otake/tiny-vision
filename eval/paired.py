"""Recompute greedy matches using the fixed predictions and COCO rectangles (CC BY 4.0)."""
from pathlib import Path
import json,os,sys,csv
folder=Path('results')
path=folder/'check8-boxes.json'
if '--extract' in sys.argv:
 rows=json.loads((Path(os.getenv('PEOPLE_ROOT','/tmp/peopledata'))/'check8.json').read_text())
 data=[dict(key='check8'+r['name'],width=r['width'],height=r['height'],**{k:[[b[a] for a in 'xywh']for b in r[k]]for k in ('gt','ignore')})for r in rows]
 path.write_text(json.dumps(data,separators=(',',':')))
data=json.loads(path.read_text())
def iou(a,b):
 x,y,w,h=a[:4];u,v,s,t=b[:4]
 z=max(0,min(x+w,u+s)-max(x,u))*max(0,min(y+h,v+t)-max(y,v))
 return z/(w*h+s*t-z)
def match(row,r):
 assert row['key']==r['key'] and len(r['gt'])==row['n']
 seen=set();fp=ignored=0
 for b in row['boxes']:
  best,i=max([(iou(b,g),j)for j,g in enumerate(r['gt'])if j not in seen]+[(0,-1)])
  if best>=.5:seen.add(i)
  elif any(iou(b,g)>=.5 for g in r['ignore']):ignored+=1
  else:fp+=1
 assert (len(seen),fp,ignored)==(row['tp'],row['fp'],row['ignored'])
 return seen
def get(k):
 return json.loads((folder/(k+'-check8.json')).read_text())['rows']
rows=[]
for v7,v8,s,r in zip(get('v7'),get('v8'),get('strict'),data,strict=True):
 a,b,c=[match(z,r)for z in (v7,v8,s)]
 for i,(x,y,w,h)in enumerate(r['gt']):
  rows.append(dict(small=h<r['height']/4,upper=y+h/2<.4*r['height'],v7=i in a,v8=i in b,strict=i in c))
with (folder/'paired.csv').open('w')as f:
 out=csv.writer(f);out.writerow('group n v7 v8 strict both gained lost missed_both'.split())
 for g,part in [('all',rows),('small',[a for a in rows if a['small']]),('upper',[a for a in rows if a['upper']]),('small_or_upper',[a for a in rows if a['upper'] or a['small']]),('others',[a for a in rows if not(a['upper'] or a['small'])])]:
  item=[g,len(part),*[sum(r[k]for r in part)for k in ('v7','v8','strict')],*[sum((r['v7'],r['v8'])==t for r in part)for t in [(1,1),(0,1),(1,0),(0,0)]]]
  out.writerow(item);print(*item)
