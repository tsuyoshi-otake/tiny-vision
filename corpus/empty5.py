"""Additional negative control. Select only photos with zero COCO person annotations.
Neither upright-person filtering nor prediction scores are used in the selection.
"""
import csv, hashlib, json, mmap, os, re
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from PIL import Image
from split import ROOT, items
from order import order
from download import fetch

SRC = Path(__file__).resolve().parent
SEED = b'tiny-vision-v5-no-person-annotations-v1/'
def rank(i):
    return hashlib.sha256(SEED+str(i).encode()).digest()

def previous():
    old = {r['id'] for r in order()[:1240]}
    seen = set()
    for tag in ('set','final','check3','dev4','check4','train5','dev5','check5'):
        for r in json.loads((ROOT/(tag+'.json')).read_text()):
            old.add(r['id'])
            seen.add(r['sha256'])
    seen.update(hashlib.sha256(p.read_bytes()).hexdigest() for p in (ROOT/'train').glob('*.jpg'))
    assert len(old)==4790
    return old,seen

def sample(old):
    src=ROOT/'person.json'
    with src.open('rb') as fp,mmap.mmap(fp.fileno(),0,access=mmap.ACCESS_READ) as f:
        assert hashlib.sha256(f).hexdigest()=='7fc1549d934547c470384d8a207c38707ca33fc016d00e33b795e408603af83e'
        mark=f.find(b'"annotations":')
        start=f.find(b'"images":')
        stop=f.find(b'"categories":',mark)
        # The file checksum above fixes the exact JSON serialization.
        ids=[int(m[1]) for m in re.compile(rb'"image_id":\s*(\d+)').finditer(f,mark,stop)]
        assert len(ids)==262465,len(ids)
        positive=set(ids)
        assert old<=positive
        rows=items(f,start,f.rfind(b']',start,mark),b'{"license":')
        pool=[r for r in rows if r['license'] in (4,5,7,8) and r['id'] not in positive and r['id'] not in old]
        chosen=sorted(pool,key=lambda r:rank(r['id']))[:100]
        print('COCO annotation count, annotated images, eligible photos, selected',len(ids),len(positive),len(pool),len(chosen),flush=True)
        assert len(set(r['id'] for r in chosen)-old)==100
        return [dict(name=r['file_name'].split('.')[0],id=r['id'],width=r['width'],height=r['height'],
            license=r['license'],flickr=r['flickr_url'],url=r['coco_url'],gt=[],ignore=[],
            file=str(ROOT/'empty5'/r['file_name'])) for r in chosen]

def get(r):
    for _ in range(3):
        row=fetch(r)
        if row:
            return row
    raise OSError('download failed. Re-run the command.')

def main():
    old,seen=previous()
    selected=sample(old)
    (ROOT/'empty5').mkdir(exist_ok=True)
    with ThreadPoolExecutor(int(os.environ.get('WORKERS','12'))) as workers:
        records=list(workers.map(get,selected))
    sha={r['sha256'] for r in records}
    assert len(sha)==100 and sha.isdisjoint(seen)
    lines=[['image_id','sha256','n_instances','n_ignore','license_id','url','flickr']]
    for row in records:
        with Image.open(row['file']) as im:
            im.load()
            assert im.size==(row['width'],row['height'])
        lines.append(list(map(str,[row['id'],row['sha256'],0,0,row['license'],row['url'],row['flickr']])))
    ledger=SRC/'empty5.csv'
    if ledger.exists():
        with ledger.open() as f:
            assert list(csv.reader(f))==lines
    else:
        with ledger.open('x',newline='') as f:
            csv.writer(f,lineterminator='\n').writerows(lines)
    out=ROOT/'empty5.json'
    txt=json.dumps(records,separators=(',',':'))
    if out.exists():
        assert out.read_text()==txt
    else:
        stage=ROOT/'stage-empty5.json'
        stage.write_text(txt)
        stage.replace(out)
    print('licenses', Counter(r['license'] for r in records))
    print('ledger SHA256',hashlib.sha256(ledger.read_bytes()).hexdigest())
if __name__=='__main__':
    main()
