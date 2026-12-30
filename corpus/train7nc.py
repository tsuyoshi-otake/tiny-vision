"""CC BY-NC 2.0 research training photos. Existing COCO splits only used for deduplication."""
import csv,hashlib,json,os,mmap,sys,time
from pathlib import Path
from collections import Counter,defaultdict
from concurrent.futures import ThreadPoolExecutor
from PIL import Image
from split import ROOT,items,valid
from download import fetch
from check6 import old_ids

SRC=Path(__file__).resolve().parent
LABEL='train7nc'
KEY='tiny-vision-v7-nc-v1/'
def rank(i):return hashlib.sha256(f'{KEY}{i}'.encode()).digest()
def hard(b,h):return b['h']<h*.25 or b['y']+.5*b['h']<h*.4
def photo(url):return url.split('/')[-1].split('_')[0]

def prev():
    csvbase=Path(os.environ.get('MANIFEST_DIR',Path(sys.modules['split'].__file__).parent))
    blocked=old_ids()
    digests=set()
    for k in ('manifest','extra','check3','check4','dev4','train5','dev5','check5','empty5','train6','neg6','bgdev6','check6','bgtest6'):
        with (csvbase/(k+'.csv')).open()as f:
            for r in csv.DictReader(f):
                blocked.add(int(r['image_id']))
                digests.add(r['sha256'])
    assert len(blocked)==7370 and len(digests)==7354
    for f in (ROOT/'train').glob('*.jpg'):
        if int(f.stem) in blocked:digests.add(hashlib.sha256(f.read_bytes()).hexdigest())
    return blocked,digests

def choose(blocked):
    src=ROOT/'person.json'
    with src.open('rb') as fp,mmap.mmap(fp.fileno(),0,access=mmap.ACCESS_READ) as f:
        assert hashlib.sha256(f).hexdigest()=='7fc1549d934547c470384d8a207c38707ca33fc016d00e33b795e408603af83e'
        f.madvise(mmap.MADV_DONTNEED)
        mark=f.find(b'"annotations":'); start=f.find(b'"images":')
        records={}; old_photos=set(); remaining={}
        for r in items(f,start,f.rfind(b']',start,mark),b'{"license":'):
            i=r['id']
            if i in blocked:old_photos.add(photo(r['flickr_url']))
            elif r['license']==2:records[i]=r
            elif r['license'] in (4,5,7,8):remaining[i]=photo(r['flickr_url'])
        f.madvise(mmap.MADV_DONTNEED)
        a0=f.find(b'{"segmentation":',mark)
        a1=f.rfind(b']',a0,f.find(b'"categories":',a0))
        gt=defaultdict(list); ignore=defaultdict(list); reserved=set()
        for n,ann in enumerate(items(f,a0,a1,b'{"segmentation":')):
            if not n%5000:f.madvise(mmap.MADV_DONTNEED)
            i=ann['image_id']
            if i in remaining:
                if valid(ann) and any(len(p)>=6 for p in ann['segmentation']):reserved.add(i)
                continue
            if i not in records:continue
            box=dict(zip(('x','y','w','h'),ann['bbox']))
            if valid(ann):
                ps=[list(zip(poly[::2],poly[1::2])) for poly in ann['segmentation'] if len(poly)>=6]
                if ps:
                    box.update(id=ann['id'],poly=max(ps,key=len),polys=ps,keypoints=ann['keypoints'],area=ann['area'])
                    gt[i].append(box)
                    continue
            ignore[i].append(box)
        assert len(reserved)==993
        old_photos.update(remaining[i] for i in reserved)
        groups=[[],[]]
        for i in sorted(gt,key=rank):
            groups[int(not any(hard(g,records[i]['height'])for g in gt[i]))].append(i)
        assert list(map(len,groups))==[1498,2289]
        chosen=[i for pair in zip(groups[0][:1240],groups[1][:1240]) for i in pair]
        assert len(set(chosen))==2480 and set(chosen).isdisjoint(blocked|reserved)
        photos={photo(records[i]['flickr_url'])for i in chosen}
        assert len(photos)==2480 and photos.isdisjoint(old_photos)
        subset=[]
        for i in chosen:
            r=records[i]
            subset.append(dict(name=r['file_name'].split('.')[0],id=i,width=r['width'],height=r['height'],license=r['license'],flickr=r['flickr_url'],url=r['coco_url'],gt=gt[i],ignore=ignore[i],file=str(ROOT/LABEL/r['file_name'])))
        gs=[g['id']for r in subset for g in r['gt']]
        assert len(set(gs))==len(gs)
        print('old IDs',len(blocked),'untouched',len(reserved),'including alternates',len(chosen),'instances',len(gs),'hard',sum(hard(g,r['height'])for r in subset for g in r['gt']),'ignore',sum(len(r['ignore'])for r in subset),flush=True)
        return subset

def store(rows):
    header=['image_id','sha256','n_instances','n_ignore','license_id','url','flickr']
    lines=[header]+[list(map(str,[r['id'],r['sha256'],len(r['gt']),len(r['ignore']),r['license'],r['url'],r['flickr']]))for r in rows]
    ledger=SRC/(LABEL+'.csv')
    if ledger.exists():
        with ledger.open()as f:assert list(csv.reader(f))==lines
    else:
        with ledger.open('x',newline='')as f:csv.writer(f,lineterminator='\n').writerows(lines)
    final=ROOT/(LABEL+'.json')
    text=json.dumps(rows,separators=(',',':'))
    if final.exists(): assert final.read_text()==text
    else:
        tmp=ROOT/(LABEL+'.stage.json');tmp.write_text(text);tmp.replace(final)
    print('targets',sum(len(r['gt'])for r in rows),'ignore',sum(len(r['ignore'])for r in rows),'hard',sum(hard(g,r['height'])for r in rows for g in r['gt']))
    print('images',len(rows),'distribution',Counter(len(r['gt'])for r in rows),'manifest',hashlib.sha256(ledger.read_bytes()).hexdigest(),flush=True)

def main():
    blocked,seen=prev()
    possible=choose(blocked)
    rows=possible[:2400]
    more=[iter(possible[2400::2]),iter(possible[2401::2])]
    bad=[]
    (ROOT/LABEL).mkdir(exist_ok=True)
    def acquire(r):
        for trial in range(3):
            result=fetch(r)
            if result:return result
        raise OSError('retry same command')
    t=time.time()
    size=0
    with ThreadPoolExecutor(int(os.environ.get('WORKERS','16')))as pool:
        for n,r in enumerate(pool.map(acquire,rows),1):
            while r['sha256'] in seen:
                nr=next(more[(n-1)%2])
                bad.append((r['id'],r['sha256'],nr['id'],r['url'],r['flickr']))
                print('duplicate',bad[-1],flush=True)
                r=acquire(nr)
                rows[n-1]=r
            assert r['sha256'] not in seen
            seen.add(r['sha256'])
            size+=Path(r['file']).stat().st_size
            with Image.open(r['file'])as im:
                im.load()
                assert im.size==(r['width'],r['height']) and im.format=='JPEG'
            if n%100==0:print('ready',n,size,round(time.time()-t,1),flush=True)
    excl=SRC/'excluded7nc.csv'
    lines=[['excluded_id','jpeg_sha256','replacement_id','url','flickr']]+[list(map(str,x))for x in bad]
    if excl.exists():
        with excl.open()as f:assert list(csv.reader(f))==lines
    else:
        with excl.open('x',newline='')as f:csv.writer(f,lineterminator='\n').writerows(lines)
    for i,sha,*_ in bad:
        f=ROOT/LABEL/('%012d.jpg'%i)
        assert hashlib.sha256(f.read_bytes()).hexdigest()==sha
        f.unlink()
    # The second pass is fixed by the decoded RGB comparison, after JPEG replacement.
    pixel_excl=SRC/'excluded_rgb7nc.csv'
    if pixel_excl.exists():
        from audit7nc import digest
        with pixel_excl.open()as f:
            remove={int(x['excluded_id']):x for x in csv.DictReader(f)}
        for j,r in enumerate(rows):
            if r['id'] not in remove:continue
            x=remove.pop(r['id'])
            assert r['sha256']==x['jpeg_sha256'] and digest(r['file']).hex()==x['pixel_sha256']
            nr=next(more[j%2])
            assert nr['id']==int(x['replacement_id'])
            rows[j]=acquire(nr)
            assert nr['sha256'] not in seen
            seen.add(nr['sha256'])
            Path(r['file']).unlink()
        assert not remove
    store(rows)

if __name__=='__main__':main()
