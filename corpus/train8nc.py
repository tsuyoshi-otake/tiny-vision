"""New, noncommercial, COCO train2017 training only. See TRAIN8NC.md."""
import urllib.request,ssl,argparse,csv,json,math,mmap,sys,hashlib,os,time,io
from collections import Counter,defaultdict
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from index8 import SRC,BASE,previous8,index
from check7 import ANNOTATION_SHA,HEADER,flickr,sha,digest,csv_text,ledger_row
from split import ROOT,items,valid
LABEL='train8nc'
KEY='tiny-vision-v8-nc-v1/'
def rank(i):return sha(f'{KEY}{i}'.encode())
def annotations(f):
    a0=f.find(b'{"segmentation":',f.find(b'"annotations":'))
    a1=f.rfind(b']',a0,f.find(b'"categories":',a0))
    for n,a in enumerate(items(f,a0,a1,b'{"segmentation":'),1):
        if n%4096==0 and hasattr(f,'madvise'):f.madvise(mmap.MADV_DONTNEED)
        yield a
    assert n==262465
def sequence(paths):
    rejected=set()
    for k in ('excluded7nc','excluded_rgb7nc'):
        with (BASE/(k+'.csv')).open()as fp:
            rejected.update(int(r['excluded_id']) for r in csv.DictReader(fp))
    assert len(rejected)==3 and rejected.isdisjoint(paths)
    records={};seen_flickr={};reserve={};eligible=set();reserved=set()
    with (ROOT/'person.json').open('rb')as fp,mmap.mmap(fp.fileno(),0,access=mmap.ACCESS_READ)as f:
        assert sha(f)==ANNOTATION_SHA
        if hasattr(f,'madvise'):f.madvise(mmap.MADV_DONTNEED)
        start=f.find(b'"images":')
        for r in items(f,start,f.rfind(b']',start,f.find(b'"annotations":')),b'{"license":'):
            i=r['id'];lic=r['license']
            if i in paths:seen_flickr[flickr(r['flickr_url'])]=i
            elif lic in (4,5,7,8):reserve[i]=flickr(r['flickr_url'])
            elif lic in (1,2) and i not in rejected:records[i]=r
        assert len(seen_flickr)==10220
        for a in annotations(f):
            i=a['image_id']
            if i not in records and i not in reserve: continue
            if valid(a) and any(len(p)>=6 for p in a['segmentation']):
                if i in records:eligible.add(i)
                else:reserved.add(i)
    assert len(reserved)==693
    seen_flickr.update((reserve[i],i)for i in reserved)
    order=sorted(eligible,key=lambda i:(-records[i]['license'],rank(i)))
    assert set(order).isdisjoint(paths) and set(order).isdisjoint(reserved)
    print('candidate photos by license',Counter(records[i]['license']for i in order),'reserved',len(reserved),flush=True)
    out=[]
    for i in order:
        r=records[i];name=r['file_name']
        out.append(dict(name=Path(name).stem,id=i,width=r['width'],height=r['height'],license=r['license'],flickr=r['flickr_url'],url=r['coco_url'],gt=[],ignore=[],file=str(ROOT/LABEL/name)))
    return out,seen_flickr
def annotate(rows,inst):
    record={r['id']:r for r in rows}
    assert len(record)==len(rows)
    with (ROOT/'person.json').open('rb')as fp,mmap.mmap(fp.fileno(),0,access=mmap.ACCESS_READ)as f:
        for ann in annotations(f):
            i=ann['image_id']
            if i not in record:continue
            r=record[i];box=dict(zip(('x','y','w','h'),ann['bbox']))
            if valid(ann):
                ps=[list(zip(p[::2],p[1::2]))for p in ann['segmentation'] if len(p)>=6]
                if ps:
                    assert ann['id']not in inst
                    inst.add(ann['id'])
                    box.update(id=ann['id'],poly=max(ps,key=len),polys=ps,keypoints=ann['keypoints'],area=ann['area'])
                    r['gt'].append(box)
                    continue
            r['ignore'].append(box)
    assert all(r['gt'] for r in rows)
def acquire(row,client):
    path=Path(row['file'])
    if path.is_file():
        a,b=digest(path,(row['width'],row['height']))
        return path,a,b
    if client is None:raise FileNotFoundError(path)
    tmp=SRC/'staging'/path.name
    urls=['https://s3.amazonaws.com/images.cocodataset.org/train2017/'+path.name,row['url']]
    for trial in range(5):
        try:
            if not tmp.is_file():
                with urllib.request.urlopen(urls[0 if trial<2 else trial%2],timeout=16,context=client) as res: tmp.write_bytes(res.read())
            a,b=digest(tmp,(row['width'],row['height']))
            return tmp,a,b
        except Exception as ex:
            print('retry',trial,row['id'],str(ex)[:80],flush=True)
            tmp.unlink(missing_ok=True)
    raise OSError('download failed, retry same command')
def save(rows,drops,verify):
    header=['rank_1based','image_id','reason','matched_id','sha256','rgb_sha256','url','flickr']
    output={SRC/'excluded8nc.csv':csv_text([header]+drops),
            SRC/'train8nc.csv':csv_text([HEADER]+list(map(ledger_row,rows))),
            ROOT/'train8nc.json':json.dumps(rows,separators=(',',':'))}
    for p,txt in output.items():
        if p.exists()or verify:assert p.read_text()==txt,p
    if verify:return
    for p,txt in output.items():
        if p.exists():continue
        tmp=p.with_suffix(p.suffix+'.part');tmp.write_text(txt);tmp.rename(p)
def main(args):
    _,_,paths,inst=previous8()
    if args.cache:
        files,pixels=json.loads(args.cache.read_text())
        assert set(paths)==set(files.values())==set(pixels.values())
        assert all(v is None or files.get(v)==i for i,(_,v)in paths.items())
    else:files,pixels=index(paths)
    rows,photos=sequence(paths)
    oldids=set(paths)
    print('Screened previous IDs',len(oldids),'fingerprints',len(files),flush=True)
    if args.verify:client=None
    else:
        (ROOT/LABEL).mkdir(exist_ok=True)
        (SRC/'staging').mkdir(exist_ok=True)
        client=ssl.create_default_context()
    dropped=[];ready=[];known={};nbytes=0;t=time.time()
    dfile=SRC/'excluded8nc.csv'
    if dfile.exists():
        with dfile.open()as f:
            for d in csv.DictReader(f):known[int(d['rank_1based'])]=d
    seq=iter(enumerate(rows,1))
    with ThreadPoolExecutor(args.workers)as pool:
        while len(ready)<args.count:
            batch=[]
            while len(batch)<min(240,args.count-len(ready)):
                j,row=next(seq)
                if j in known:batch.append((j,row,None))
                else:batch.append((j,row,pool.submit(acquire,row,client)))
            for j,row,future in batch:
                i=row['id'];fid=flickr(row['flickr'])
                assert i not in oldids and row['license']in (1,2)
                if future is None:
                    d=known.pop(j);a=d['sha256'];b=d['rgb_sha256']
                    assert i==int(d['image_id'])
                else:incoming,a,b=future.result()
                reason='JPEG' if a in files else 'RGB' if b in pixels else 'Flickr' if fid in photos else None
                if reason:
                    match={'JPEG':files.get(a),'RGB':pixels.get(b),'Flickr':photos.get(fid)}[reason]
                    dropped.append([j,i,reason,match,a,b,row['url'],row['flickr']])
                    print('duplicate',j,i,reason,match,flush=True)
                    if future and incoming.parent==SRC/'staging':incoming.unlink()
                    continue
                assert future is not None
                dest=Path(row['file'])
                if incoming!=dest:
                    assert not args.verify and not dest.exists()
                    incoming.replace(dest)
                row['sha256']=a
                files[a]=i;pixels[b]=i;photos[fid]=i;oldids.add(i)
                ready.append(row);nbytes+=dest.stat().st_size
                assert nbytes<=594000000
                if len(ready)%100==0:print('ready',len(ready),'bytes',nbytes,'seconds',round(time.time()-t,1),flush=True)
    assert not known and len(ready)==args.count
    annotate(ready,inst)
    save(ready,dropped,args.verify)
    print('Final photos',len(ready),'targets',sum(len(r['gt'])for r in ready),'ignore',sum(len(r['ignore'])for r in ready),
          'licenses',Counter(r['license']for r in ready),'small or upper',sum(g['h']<r['height']*.25 or g['y']+g['h']/2<r['height']*.40 for r in ready for g in r['gt']),
          'JPEG bytes',nbytes,'ledger SHA',sha((SRC/'train8nc.csv').read_bytes()),flush=True)
if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    how=p.add_mutually_exclusive_group(required=True)
    how.add_argument('--fetch',action='store_true')
    how.add_argument('--verify',action='store_true')
    p.add_argument('--workers',type=int,default=8,choices=range(1,13))
    p.add_argument('--count',type=int,default=3200,choices=(2000,3200))
    p.add_argument('--cache',type=Path)
    if not __debug__:p.error('do not disable assertions')
    main(p.parse_args())
