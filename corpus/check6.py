"""Sample new COCO train2017 images independently of detector scores.
Run after the previous COCO sampling stages, with v5 corpus scripts on PYTHONPATH.
"""
import csv,hashlib,json,os,mmap,sys
from pathlib import Path
from collections import Counter,defaultdict
from concurrent.futures import ThreadPoolExecutor
from statistics import median
from PIL import Image
from split import ROOT,items,valid,MIRROR
from download import fetch


SRC=Path(__file__).resolve().parent
KEY='tiny-vision-v6-positive-v1/'
def rank(i):
    return hashlib.sha256(f'{KEY}{i}'.encode()).digest()

def slim_rows(name):
    with (ROOT/(name+'.json')).open('rb') as fp,mmap.mmap(fp.fileno(),0,access=mmap.ACCESS_READ) as f:
        yield from items(f,0,len(f)-1,b'{"name":')

def old_ids():
    # Same ranking as order.order, retain only sort keys.
    groups=[[],[]]
    for j,r in enumerate(slim_rows('pool-long')):
        g=r['gt']
        if r['license'] in (4,5,7,8):
            groups[int(j>=2500)].append((-int(r['license']==4),-(sum(a['h'] for a in g)/len(g))**.7*len(g)**.3,r['id']))
    return {entry[2] for entry in (sorted(groups[0])+sorted(groups[1]))[:1240]}

def rows(negatives):
    excluded=old_ids()
    old_hashes=set()
    old_instances=set()
    for name in ('set','final','check3','dev4','check4','train5','dev5','check5','empty5'):
        for r in slim_rows(name):
            excluded.add(r['id'])
            old_hashes.add(r['sha256'])
            old_instances.update(g['id'] for g in r['gt'])
    assert len(excluded)==4890
    old_hashes.update(hashlib.sha256(p.read_bytes()).hexdigest() for p in (ROOT/'train').glob('*.jpg') if int(p.stem) in excluded)
    src=SRC/'person.json'
    if not src.is_file():src=ROOT/'person.json'
    with src.open('rb') as fp,mmap.mmap(fp.fileno(),0,access=mmap.ACCESS_READ) as f:
        assert hashlib.sha256(f).hexdigest()=='7fc1549d934547c470384d8a207c38707ca33fc016d00e33b795e408603af83e'
        mark=f.find(b'"annotations":')
        start=f.find(b'"images":')
        records={r['id']:r for r in items(f,start,f.rfind(b']',start,mark),b'{"license":') if r['license'] in (4,5,7,8) and r['id'] not in excluded}
        if negatives:
            import re
            ids=[int(m[1]) for m in re.compile(rb'"image_id":\s*(\d+)').finditer(f,mark,f.find(b'"categories":',mark))]
            assert len(ids)==262465
            pos=set(ids)
            pool=set(records)-pos
            assert len(pool)==14223
            chosen=sorted(pool,key=lambda i:hashlib.sha256(f'tiny-vision-v6-background-v1/{i}'.encode()).digest())[:1430]
            print('Negative pool',len(pool),flush=True)
            assert len(set(chosen)-excluded)==1430
            subset=[]
            for i in chosen:
                r=records[i]
                subset.append(dict(name=r['file_name'].split('.')[0],id=i,width=r['width'],height=r['height'],license=r['license'],flickr=r['flickr_url'],url=r['coco_url'],gt=[],ignore=[]))
            return subset,old_hashes,old_instances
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
        chosen=sorted(gt,key=rank)[:1050]
        print('Eligible photos',len(gt),'selected',len(chosen),'targets',sum(len(gt[i]) for i in chosen),flush=True)
        assert len(chosen)==1050 and set(chosen).isdisjoint(excluded)
        subset=[]
        for i in chosen:
            r=records[i]
            subset.append(dict(name=r['file_name'].split('.')[0],id=i,width=r['width'],height=r['height'],license=r['license'],flickr=r['flickr_url'],url=r['coco_url'],gt=gt[i],ignore=ignore[i]))
        return subset,old_hashes,old_instances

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
            if label=='neg6' and len(records)==300 and not (ROOT/'neg6.partial.json').exists():
                partial=ROOT/'neg6.partial.json'
                tmp=ROOT/'stage-neg6.partial.json'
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
    print('images, selected, ignore',len(records),len(gs),sum(len(r['ignore']) for r in records))
    print('distribution',Counter(len(r['gt'])for r in records))
    if gs: print('median height',median(g['h'] for g in gs))
    print('licenses',Counter(r['license'] for r in records))
    print('ledger SHA256',hashlib.sha256(ledger.read_bytes()).hexdigest())

def main():
    neg,prev,instances=rows(True)
    print('neg6',flush=True)
    prepare('neg6',neg[:1100],prev,instances)
    pos,_,_=rows(False)
    assert {r['id'] for r in pos}.isdisjoint(r['id'] for r in neg)
    assert len(prev)>=5974
    for label,part in [('train6',pos[:650]),('bgdev6',neg[1100:1280]),('check6',pos[650:]),('bgtest6',neg[1280:])]:
        print(label,flush=True)
        prepare(label,part,prev,instances)

if __name__=='__main__':main()
