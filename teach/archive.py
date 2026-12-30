"""Export only generated labels, not source RGB images. Masks preserve training sample order."""
from pathlib import Path
import csv,base64,json,hashlib,os
import numpy as np
out=Path('labels');out.mkdir(exist_ok=True)
teacher=Path(os.getenv('TEACH','/tmp/teach'))
records=[]
for name in ['coco','mot']:
 rows=json.loads((teacher/(name+'.json')).read_text())
 clips=np.memmap(teacher/(name+'.mask'),dtype=np.uint8,mode='r').reshape(-1,64,32,4)
 bymask={}
 for j,a in enumerate(clips):
    bymask.setdefault(np.packbits(a[:,:,3]).tobytes(),[]).append(j)
 assert sum(len(r['gt']) for r in rows)==len(clips)
 print(name,len(rows),len(clips),len(bymask))
 ordered=[None]*len(clips)
 for row in rows:
    for t in row['gt']:
        mask=base64.b64decode(t['bits'])
        assert len(mask)==256
        j=bymask[mask].pop()
        ordered[j]={'row':j,'image':row['name'],'instance':t['id'],**{k:t[k] for k in ['x','y','w','h','conf','flip_iou','box_iou','polygon_iou']}}
 with (out/(name+'.csv')).open('w') as f:
    w=csv.DictWriter(f,fieldnames=ordered[0].keys(),lineterminator='\n');w.writeheader();w.writerows(ordered)
 m=np.packbits(clips[...,3],axis=-1)
 (out/(name+'.bits')).write_bytes(m.tobytes())
 assert np.array_equal(np.unpackbits(m,axis=-1),clips[...,3])
 if name=='mot':
    assert len(set((o['image'].rsplit('-',1)[0],o['instance']) for o in ordered))==len(ordered)
 else:
    assert len(set(o['instance'] for o in ordered))==len(ordered)
 for q in ['conf','box_iou','flip_iou','polygon_iou']:
    v=[o[q] for o in ordered if o[q]!=None]
    if v: print(name,q,'min,median,avg',min(v),np.median(v),np.mean(v))
 print(name,'duplicate mask rasters',len(clips)-len(bymask))
 records.extend([dict(src=name,id=entry['row'],img=entry['image'],c=entry['flip_iou'],bits=base64.b64encode(m[entry['row']].tobytes()).decode('ascii')) for entry in ordered])
(output:=Path('demo/masks.json')).write_text(json.dumps(records,separators=(',',':')))
sets=json.load(open(Path(os.getenv('PEOPLE_ROOT','/tmp/peopledata'))/'set.json'))
with (out/'split.csv').open('w') as f:
 w=csv.writer(f,lineterminator='\n');w.writerow(['image','partition','eligible'])
 for n,row in enumerate(sets):
    w.writerow([row['name'],'test' if not n%10 else 'dev' if n%25==1 else 'train',len(row['gt'])])
b={r['img'] for r in records if r['src']=='coco'}
assert b.isdisjoint({r['name'] for n,r in enumerate(sets) if n%10==0 or n%25==1})
print(len(records),'labels. No overlap with test or development photos.')
