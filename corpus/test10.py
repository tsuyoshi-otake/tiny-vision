"""Exercise only mock ranks, no photos or external dataset required."""
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from unittest.mock import patch
import check10

def synthetic(root, index, prefix):
    stream=[]
    for i in range(1,93):
        path = root/prefix/(str(i)+'.jpg')
        record=dict(file=str(path), id=i, flickr=f'folder/{i}_xx.jpg',gt=[{'id':i}],sha256=f'sha{i}')
        stream.append((1951+i,record))
    paths,photos,ann,files,pixels,plain=index
    for n in range(1,8):paths[n]=None
    photos[10]=109
    files['sha9']=110
    pixels['pix12']=111
    plain['p15']=112
    return stream

def mock_acquire(row,verify):
    i=row['id']
    assert i not in (*range(1,8),10)
    path=Path(row['file'])
    temp=path.parent.parent/'staging'/path.name
    if not path.exists() and not verify:
        temp.parent.mkdir(exist_ok=True);temp.touch()
    incoming=path if path.exists()else temp
    assert incoming.exists()
    return (f'sha{i}',f'pix{i}',f'p{i}',incoming)

with TemporaryDirectory(dir=Path(__file__).resolve().parent)as t:
    check10.ROOT=root=Path(t)
    prefix='mock'
    with patch.object(check10,'acquire',mock_acquire):
        for workers in [1,3,12]:
            for verify in [False,True]:
                index=({}, {}, set(), {}, {}, {})
                stream=synthetic(root,index,prefix)
                kept,dropped=check10.consume(prefix,stream,index,{i:'fitseat'for i in range(1,8)},SimpleNamespace(workers=workers,verify=verify))
                assert len(kept)==81
                assert [r[2] for r in dropped]==[1,2,3,4,5,6,7,9,10,12,15]
                assert all(a['id']<b['id']for a,b in zip(kept, kept[1:]))
        for verify in [False,True]:
            index=({}, {}, set(), {}, {}, {})
            stream=synthetic(root,index,'mockbg')
            kept,dropped=check10.consume('mockbg',stream,index,{},SimpleNamespace(workers=3,verify=verify),62)
            assert len(kept)==62 and len(dropped)==11
            assert kept[-1]['id']==73
    for k in check10.PRIOR: check10.ledger(k)
    print('Validated synthetic tail, exclusions, optional controls and metadata digests.')
