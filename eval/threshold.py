"""Report production JavaScript results on development images. Tests are not read here."""
from pathlib import Path
import numpy as np, json,csv
p=Path('results')
def read(k):
 return json.loads((p/('cal-'+k+'.json')).read_text())
dev=[r for k in ('dev4','dev','dev5')for r in read(k)]
bg=read('bgdev6')
assert len(dev)==449 and len(bg)==180
def calc(t):
 n=sum(r['gt'] for r in dev)
 hits=[y for r in dev for s,y in r['scores'] if s>=t]
 tp=sum(hits)
 m=len(hits)
 z=[sum(s>=t for s,y in r['scores']) for r in bg]
 return [t,n,tp,m-tp,n-tp,100*tp/max(1,m),100*tp/n,200*tp/(n+m),sum(b>0 for b in z),sum(z),200*tp/(n+m+sum(z))]
with open(p/'thresholds.csv','w') as f:
 w=csv.writer(f);w.writerow(['threshold','gt','tp','fp','fn','precision','recall','F1','bg_images_with_detections','bg_boxes','combined_F1'])
 for j in range(14,51):
  a=calc(j/20)
  w.writerow(a)
  if j in (14,24) or (a[5]>=80 and calc((j-1)/20)[5]<80):print([round(float(b),4) for b in a])
