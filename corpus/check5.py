"""Sample new COCO train2017 images independently of detector scores.
Import the v3 corpus scripts; prepare the 1900 training images first.
"""
import csv,hashlib,json,os,mmap,sys
from pathlib import Path
from collections import Counter,defaultdict
from concurrent.futures import ThreadPoolExecutor
from statistics import median
from PIL import Image
from split import ROOT,items,valid,MIRROR
from download import fetch
from order import order

SRC=Path(__file__).resolve().parent
KEY='tiny-vision-v5-three-independent-splits-v1/'
def rank(i):
    return hashlib.sha256(f'{KEY}{i}'.encode()).digest()

def rows():
    prior=json.loads((ROOT/'set.json').read_text())+json.loads((ROOT/'final.json').read_text())
    prior+=json.loads((ROOT/'check3.json').read_text())
    prior+=json.loads((ROOT/'dev4.json').read_text())+json.loads((ROOT/'check4.json').read_text())
    excluded={r['id'] for r in prior}|{r['id'] for r in order()[:1240]}
    assert len(excluded)==2140
    old_hashes={r['sha256'] for r in prior}
    old_hashes.update(hashlib.sha256(p.read_bytes()).hexdigest() for p in (ROOT/'train').glob('*.jpg') if int(p.stem) in excluded)
    src=SRC/'person.json'
    if not src.is_file():src=ROOT/'person.json'
    with src.open('rb') as fp,mmap.mmap(fp.fileno(),0,access=mmap.ACCESS_READ) as f:
        assert hashlib.sha256(f).hexdigest()=='7fc1549d934547c470384d8a207c38707ca33fc016d00e33b795e408603af83e'
        mark=f.find(b'"annotations":')
        start=f.find(b'"images":')
        records={r['id']:r for r in items(f,start,f.rfind(b']',start,mark),b'{"license":') if r['license'] in (4,5,7,8) and r['id'] not in excluded}
        a0=f.find(b'{"segmentation":',mark)
        a1=f.rfind(b']',a0,f.find(b'"categories":',a0))
        gt=defaultdict(list)
        ignore=defaultdict(list)
        for ann in items(f,a0,a1,b'{"segmentation":'):
            i=ann['image_id']
            if i not in records: continue
            box=dict(zip(('x','y','w','h'),ann['bbox']))
            if valid(ann):
                ps=[list(zip(poly[::2],poly[1::2])) for poly in ann['segmentation'] if len(poly)>=6]
                if ps:
                    box.update(id=ann['id'],poly=max(ps,key=len),polys=ps,keypoints=ann['keypoints'],area=ann['area'])
                    gt[i].append(box)
                    continue
            ignore[i].append(box)
        chosen=sorted(gt,key=rank)[:2650]
        print('Eligible photos',len(gt),'selected',len(chosen),'targets',sum(len(gt[i]) for i in chosen),flush=True)
        assert len(chosen)==2650 and set(chosen).isdisjoint(excluded)
        subset=[]
        for i in chosen:
            r=records[i]
            subset.append(dict(name=r['file_name'].split('.')[0],id=i,width=r['width'],height=r['height'],license=r['license'],flickr=r['flickr_url'],url=r['coco_url'],gt=gt[i],ignore=ignore[i]))
        return subset,old_hashes,{t["id"] for r in prior for t in r["gt"]}

def prepare(label,subset,prev,instances):
    (ROOT/label).mkdir(exist_ok=True)
    for r in subset:
        r['file']=str(ROOT/label/(r['name']+'.jpg'))
    def get(r):
        for retry in range(3):
            record=fetch(r)
            if record:return record
        raise OSError('download failed, rerun command')
    records=[]
    checks=set()
    with ThreadPoolExecutor(int(os.environ.get('WORKERS','16'))) as workers:
        for rec in workers.map(get,subset):
            assert rec['sha256'] not in prev and rec['sha256'] not in checks
            checks.add(rec['sha256'])
            records.append(rec)
            if label=='train5' and len(records)%200==0 and not (ROOT/'train5.json').exists():
                partial=ROOT/'train5.partial.json'
                tmp=ROOT/'stage-train5.partial.json'
                tmp.write_text(json.dumps(records,separators=(',',':')))
                tmp.replace(partial)
                print(label,len(records),sum(len(z['gt']) for z in records),flush=True)
    sha={r['sha256'] for r in records}
    assert len(sha)==len(subset) and sha.isdisjoint(prev)
    gs=[g for r in records for g in r['gt']]
    assert len({g['id'] for g in gs})==len(gs)
    assert instances.isdisjoint(g['id'] for g in gs)
    prev.update(sha)
    instances.update(g['id'] for g in gs)
    header=['image_id','sha256','n_instances','n_ignore','license_id','url','flickr']
    lines=[header]
    for row in records:
        with Image.open(row['file']) as im:
            im.load()
            assert im.size==(row['width'],row['height'])
        lines.append(list(map(str,[row['id'],row['sha256'],len(row['gt']),len(row['ignore']),row['license'],row['url'],row['flickr']])))
    ledger=SRC/(label+'.csv')
    if ledger.exists():
        with ledger.open() as f:assert list(csv.reader(f))==lines
    else:
        with ledger.open('x',newline='') as f:csv.writer(f,lineterminator='\n').writerows(lines)
    final=ROOT/(label+'.json')
    text=json.dumps(records,separators=(',',':'))
    if final.exists():
        assert final.read_text()==text
    else:
        out=ROOT/('stage-'+label+'.json')
        out.write_text(text)
        out.replace(final)
    if label=='train5':
        (ROOT/'train5.partial.json').unlink(missing_ok=True)
    print('images, selected, ignore',len(records),len(gs),sum(len(r['ignore']) for r in records))
    print('distribution',Counter(len(r['gt'])for r in records))
    print('median height',median(g['h'] for g in gs))
    print('licenses',Counter(r['license'] for r in records))
    print('ledger SHA256',hashlib.sha256(ledger.read_bytes()).hexdigest())

def main():
    subset,prev,instances=rows()
    for label,part in [('train5',subset[:1900]),('dev5',subset[1900:2150]),('check5',subset[2150:])]:
        print(label,flush=True)
        prepare(label,part,prev,instances)

if __name__=='__main__':main()
