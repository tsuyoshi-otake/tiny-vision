"""Offline replay. Check selection, local JPEGs, substitutes, and COCO annotations against both ledgers."""
from train7nc import SRC,ROOT,LABEL,prev,choose,hard,photo
from check6 import slim_rows
import csv,hashlib,json
from pathlib import Path
from collections import Counter

def replay():
    blocked,seen=prev()
    possible=choose(blocked)
    more=[iter(possible[2400::2]),iter(possible[2401::2])]
    with (SRC/'excluded7nc.csv').open()as f:
        excluded={int(x['excluded_id']):x for x in csv.DictReader(f)}
    initial=possible[:2400]
    for j,p in enumerate(initial):
        while p['id'] in excluded:
            x=excluded.pop(p['id'])
            assert x['url']==p['url'] and x['flickr']==p['flickr']
            assert x['jpeg_sha256'] in seen
            p=initial[j]=next(more[j%2])
            assert p['id']==int(x['replacement_id'])
    assert not excluded
    with (SRC/'excluded_rgb7nc.csv').open()as f:
        excluded={int(x['excluded_id']):x for x in csv.DictReader(f)}
    counts=Counter()
    with (SRC/'train7nc.csv').open() as f:
        for j,(p,a,b) in enumerate(zip(initial,slim_rows(LABEL),csv.DictReader(f),strict=True)):
            while p['id'] in excluded:
                x=excluded.pop(p['id'])
                assert x['url']==p['url'] and x['flickr']==p['flickr']
                assert int(x['matched_id']) in blocked
                p=next(more[j%2])
                assert p['id']==int(x['replacement_id'])
            raw=Path(p['file']).read_bytes()
            p['sha256']=hashlib.sha256(raw).hexdigest()
            assert p['sha256'] not in seen
            seen.add(p['sha256'])
            assert b['sha256']==p['sha256']
            assert p['id']==int(b['image_id'])
            assert json.loads(json.dumps(p))==a
            assert (j%2==0)==any(hard(g,p['height'])for g in p['gt'])
            counts['photos']+=1
            counts['targets']+=len(p['gt'])
            counts['ignore']+=len(p['ignore'])
            counts['bytes']+=len(raw)
            for g in p['gt']:
                counts['small_or_upper']+=hard(g,p['height'])
                counts['small']+=g['h']<p['height']*.25
                counts['upper']+=(g['y']+.5*g['h'])<p['height']*.4
    assert not excluded and counts['photos']==2400
    print('Selection, all retained JPEGs, boxes, polygons and keypoints verified against source',dict(counts))
if __name__=='__main__':replay()
