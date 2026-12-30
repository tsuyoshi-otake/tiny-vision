"""Isolated fabricated records only. No real dataset or image files."""
import csv
import json
import resource
from pathlib import Path
from types import SimpleNamespace
from tempfile import TemporaryDirectory
from unittest.mock import patch
import supplement10 as s

def make_data(root):
    photos, anns = [], []
    def append(i, visible, ann_id):
        k=[0]*51
        for j,y in [(5,18),(6,18),(11,48),(12,48),(15,94),(16,94),(0,6)]:
            k[j*3:j*3+3] = [50,y,2]
        anns.append(dict(segmentation=[[5,10,20,45,15,70]],num_keypoints=7 if visible else 0,
                         iscrowd=0,keypoints=k,area=1800,image_id=i,bbox=[10,0,36,100],id=ann_id))
    for i in range(1,1016):
        photos.append(dict(license=1 if i!=1015 else 4,id=i,file_name=f'{i:012}.jpg',width=120,height=100,
                           flickr_url=f'mock/{i}_xx.jpg',coco_url=f'mock/{i}'))
        append(i,i!=1014,i)
        if i%13==0:
            append(i,False,2000+i)
    raw=json.dumps(dict(images=photos,annotations=anns,categories=[]),separators=(',',':')).encode()
    (root/'person.json').write_bytes(raw)
    return len(anns),s.prev.sha(raw)

def prepare():
    return ({1012:None},{1013:1013},set(),{'prior':33},{},{'pose':44})

def mock_acquire(row,verify):
    i=row['id']
    n=rank[i]
    path=Path(row['file'])
    temp=path.parent.parent/('mock-'+path.parent.name)/path.name
    if not path.exists() and not verify:
        temp.parent.mkdir(exist_ok=True)
        temp.touch()
    incoming=path if path.exists()else temp
    assert incoming.exists()
    row['sha256']={7:'prior',503:'sha2'}.get(n,f'sha{n}')
    return (row['sha256'],'rgb1' if n==502 else f'rgb{n}','pose' if n==504 else f'p{n}',incoming)

with TemporaryDirectory(dir=Path(__file__).resolve().parent) as d:
    root=Path(d)
    s.HERE=s.ROOT=s.check10.ROOT=root
    s.ANNOTATIONS,s.prev.ANNOTATION_SHA=make_data(root)
    s.POOL=1011
    ids=sorted(range(1,1012),key=s.rank)
    rank={i:j for j,i in enumerate(ids,1)}
    with patch.object(s,'prepare',side_effect=prepare)as replay,patch.object(s.check10,'acquire',mock_acquire):
        for times,(workers,verify)in enumerate([(1,False),(3,False),(1,True)],1):
            s.main(SimpleNamespace(verify=verify,workers=workers))
            assert replay.call_count==times
            pos,dev=(json.loads((root/(k+'.json')).read_bytes()) for k in s.SPLITS)
            assert len(pos)==len(dev)==500
            assert [rank[r['id']] for r in pos]==[j for j in range(1,502)if j!=7]
            assert [rank[r['id']] for r in dev]==list(range(505,1005))
            assert all(bool(r['ignore'])==(r['id']%13==0) and len(r['gt'])==1 for r in pos+dev)
            with (root/'excluded-heldDev10.csv').open()as f:
                assert [r['reason']for r in csv.DictReader(f)]==['RGB','JPEG','poseRGB']
        (root/'heldDev10.csv').write_bytes(b'tampered')
        try:s.main(SimpleNamespace(verify=True,workers=1))
        except AssertionError as e:assert 'heldDev10.csv'in str(e)
        else:raise AssertionError('Ledger mutation missed')
print('Verified both synthetic 500-row splits, cross-split conflicts, resume, replay and tamper detection.')
print('Peak KiB',resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)
