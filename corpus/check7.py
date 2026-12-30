"""Build the next independent COCO train2017 slices. No detector dependencies."""
import argparse
import csv
from concurrent.futures import ThreadPoolExecutor
import hashlib
import io
import json
import mmap
from pathlib import Path
import struct
from collections import defaultdict

HERE = Path(__file__).resolve().parent
ANNOTATION_SHA = '7fc1549d934547c470384d8a207c38707ca33fc016d00e33b795e408603af83e'
TRAIN7NC_CSV_SHA = '0e9b74c59b32c9f12966fa5fa23315a61c9332cd772b985440c7e3c9e9a8c46a'
V5 = ('set', 'final', 'check3', 'dev4', 'check4', 'train5', 'dev5', 'check5', 'empty5')
V6_POS = ('train6', 'check6')
V6_BG = ('neg6', 'bgdev6', 'bgtest6')
SLICES = (('check7', 300), ('bgtest7', 150))
HEADER = ['image_id','sha256','n_instances','n_ignore','license_id','url','flickr']
DROP_HEADER = ['split','rank_1based','image_id','reason','matched_id','sha256','rgb_sha256']

def flickr(url):
    return int(url.rsplit('/',1)[-1].split('_')[0])

def sha(data):
    return hashlib.sha256(data).hexdigest()

def digest(path, size=None):
    from PIL import Image
    raw = path.read_bytes()
    with Image.open(io.BytesIO(raw)) as im:
        assert im.format=='JPEG' and (size is None or im.size==size), path
        pix = hashlib.sha256(struct.pack('>II',*im.size))
        pix.update(im.convert('RGB').tobytes())
    return sha(raw),pix.hexdigest()

def previous(root, train_csv):
    from check6 import slim_rows,old_ids
    before=old_ids()
    ids={}; paths={}; ann=set()
    for tag in V5+V6_POS+V6_BG+('train7nc',):
        ids[tag]=[]
        for row in slim_rows(tag):
            i=row['id']
            assert i not in paths
            ids[tag].append(i)
            paths[i]=(Path(row['file']),row['sha256'])
            for g in row['gt']:
                assert g['id'] not in ann
                ann.add(g['id'])
        if tag in V5: before.update(ids[tag])
    assert len(before)==4890 and len(paths)==9754 and len(ann)==17567
    assert sha(train_csv.read_bytes())==TRAIN7NC_CSV_SHA
    with train_csv.open() as f:
        assert [(int(r['image_id']),r['sha256']) for r in csv.DictReader(f)]==[
            (i,paths[i][1]) for i in ids['train7nc']]
    extra=before-set(paths)
    assert len(extra)==16
    for i in extra:
        paths[i]=(root/'train'/('%012d.jpg'%i),None)
    assert len(paths)==9770
    return before,ids,paths,ann

def sequence(root,before,ids,paths):
    # Validate that v6 is exactly the prefix of both lists. Do not re-seed.
    from check6 import rank
    from split import items,valid
    records={}; used_flickr={}
    gt=defaultdict(list); ignore=defaultdict(list); annotated=set()
    with (root/'person.json').open('rb') as fp,mmap.mmap(fp.fileno(),0,access=mmap.ACCESS_READ) as f:
        assert sha(f)==ANNOTATION_SHA
        if hasattr(f,'madvise'): f.madvise(mmap.MADV_DONTNEED)
        middle=f.find(b'"annotations":')
        start=f.find(b'"images":')
        for r in items(f,start,f.rfind(b']',start,middle),b'{"license":'):
            i=r['id']
            if i in paths:used_flickr[flickr(r['flickr_url'])]=i
            if i not in before and r['license'] in (4,5,7,8):records[i]=r
        assert len(used_flickr)==len(paths)
        a0=f.find(b'{"segmentation":',middle)
        a1=f.rfind(b']',a0,f.find(b'"categories":',a0))
        n=0
        for n,a in enumerate(items(f,a0,a1,b'{"segmentation":'),1):
            if not n%5000 and hasattr(f,'madvise'): f.madvise(mmap.MADV_DONTNEED)
            i=a['image_id']
            if i not in records:continue
            annotated.add(i)
            box=dict(zip(('x','y','w','h'),a['bbox']))
            if valid(a):
                ps=[list(zip(p[::2],p[1::2])) for p in a['segmentation'] if len(p)>=6]
                if ps:
                    box.update(id=a['id'],poly=max(ps,key=len),polys=ps,
                               keypoints=a['keypoints'],area=a['area'])
                    gt[i].append(box)
                    continue
            ignore[i].append(box)
        assert n==262465
    pos=sorted(gt,key=rank)
    bg=sorted(set(records)-annotated,key=lambda i:hashlib.sha256(
        f'tiny-vision-v6-background-v1/{i}'.encode()).digest())
    assert len(pos)==2043 and len(bg)==14223
    assert pos[:1050]==sum((ids[k] for k in V6_POS),[])
    assert bg[:1430]==sum((ids[k] for k in V6_BG),[])
    assert set(pos[1050:]+bg[1430:]).isdisjoint(paths)
    assert set(pos).isdisjoint(bg)
    def candidates(label,ordered,start):
        for j,i in enumerate(ordered[start:],start+1):
            r=records[i]
            row=dict(name=Path(r['file_name']).stem,id=i,width=r['width'],height=r['height'],
                     license=r['license'],flickr=r['flickr_url'],url=r['coco_url'],
                     gt=gt.get(i,[]),ignore=ignore.get(i,[]),file=str(root/label/r['file_name']))
            assert bool(row['gt'])==(label=='check7')
            assert label!='bgtest7' or not row['ignore']
            yield j,row
    return {'check7':candidates('check7',pos,1050),
            'bgtest7':candidates('bgtest7',bg,1430)},used_flickr

def csv_text(rows):
    f=io.StringIO(newline='')
    csv.writer(f,lineterminator='\n').writerows(rows)
    return f.getvalue()

def ledger_row(row):
    return [row['id'],row['sha256'],len(row['gt']),len(row['ignore']),row['license'],row['url'],row['flickr']]

def acquire(row,verify):
    from download import fetch
    path=Path(row['file'])
    incoming=path
    if not path.is_file():
        if verify: raise FileNotFoundError(path)
        incoming=path.parent.parent/('.'+path.parent.name+'-pending')/path.name
        incoming.parent.mkdir(exist_ok=True)
        target=dict(row,file=str(incoming))
        for attempt in range(3):
            if fetch(target):break
        else: raise OSError('Fetch failed. Retry the same command without changing the order.')
    byte,pix=digest(incoming,(row['width'],row['height']))
    row['sha256']=byte
    return byte,pix,incoming

def main(args):
    from split import ROOT
    before,ids,paths,ann=previous(ROOT,args.train_csv)
    choices,flickr_ids=sequence(ROOT,before,ids,paths)
    old_ids=set(paths)
    files={};pixels={}
    for i,(path,expected) in paths.items():
        if expected is None and not path.exists():
            # A clean v6 replay need not include the 16 unused prefetched JPEGs.
            # IDs and Flickr IDs remain blocked even when those JPEGs are absent.
            continue
        byte,pix=digest(path)
        assert expected is None or expected==byte, path
        assert byte not in files and pix not in pixels
        files[byte]=i;pixels[pix]=i
    print('Old image IDs excluded',len(old_ids),'old JPEGs and RGBs screened',len(files),flush=True)
    output={}; rejected=[]
    drop_path=HERE/'excluded7.csv'
    known={}; pending_checks=[]
    if drop_path.is_file():
        with drop_path.open()as f:
            for d in csv.DictReader(f):
                key=(d['split'],int(d['rank_1based']))
                assert key not in known
                known[key]=d
    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        for label,total in SLICES:
            directory=ROOT/label
            if not args.verify: directory.mkdir(exist_ok=True)
            rows=[]; stream=choices[label]
            while len(rows)<total:
                batch=[]
                while len(batch)<total-len(rows):
                    rank,row=next(stream)
                    i=row['id'];photo=flickr(row['flickr'])
                    assert i not in old_ids
                    if (label,rank) in known:
                        x=known.pop((label,rank))
                        assert i==int(x['image_id'])
                        pending_checks.append((x,photo))
                        rejected.append([x[k] for k in DROP_HEADER])
                        continue
                    if photo in flickr_ids:
                        rejected.append([label,rank,i,'Flickr',flickr_ids[photo],'',''])
                        continue
                    batch.append((rank,row,pool.submit(acquire,row,args.verify)))
                for rank,row,future in batch:
                    byte,pix,incoming=future.result()
                    i=row['id'];photo=flickr(row['flickr'])
                    kind='JPEG' if byte in files else 'RGB' if pix in pixels else 'Flickr' if photo in flickr_ids else None
                    if kind:
                        match={'JPEG':files.get(byte),'RGB':pixels.get(pix),'Flickr':flickr_ids.get(photo)}[kind]
                        rejected.append([label,rank,i,kind,match,byte,pix])
                        continue
                    if incoming!=Path(row['file']):
                        assert not args.verify and not Path(row['file']).exists()
                        incoming.replace(row['file'])
                    assert i not in old_ids
                    for g in row['gt']:
                        assert g['id'] not in ann
                        ann.add(g['id'])
                    rows.append(row)
                    old_ids.add(i);flickr_ids[photo]=i;files[byte]=i;pixels[pix]=i
            assert len(rows)==total
            assert set(directory.glob('*.jpg'))=={Path(r['file']) for r in rows}
            output[HERE/(label+'.csv')]=csv_text([HEADER]+list(map(ledger_row,rows)))
            output[ROOT/(label+'.json')]=json.dumps(rows,separators=(',',':'))
            print(label,'images',len(rows),'targets',sum(len(r['gt']) for r in rows),
                  'ignore',sum(len(r['ignore']) for r in rows),flush=True)
    assert not known
    for x,photo in pending_checks:
        conflict={'JPEG':files.get(x['sha256']),'RGB':pixels.get(x['rgb_sha256']),
                  'Flickr':flickr_ids.get(photo)}[x['reason']]
        assert conflict==int(x['matched_id'])
    output[drop_path]=csv_text([DROP_HEADER]+sorted(rejected,key=lambda x:(x[0],int(x[1]))))
    for path,text in output.items():
        if path.is_file() or args.verify:assert path.read_text()==text,path
    if args.verify:
        print('Verified',sum(n for _,n in SLICES),'photos offline, excluded duplicates',len(rejected))
        return
    for path,text in output.items():
        if path.exists():continue
        tmp=path.with_suffix(path.suffix+'.part')
        tmp.write_text(text)
        tmp.replace(path)
    print('Excluded duplicates',len(rejected),'new photos',sum(n for _,n in SLICES))

if __name__=='__main__':
    cli=argparse.ArgumentParser(description=__doc__)
    mode=cli.add_mutually_exclusive_group(required=True)
    mode.add_argument('--fetch',action='store_true',help='Fetch and verify the fixed independent sample.')
    mode.add_argument('--verify',action='store_true',help='Read-only offline verification of produced files.')
    cli.add_argument('--train-csv',type=Path,default=HERE/'train7nc.csv')
    cli.add_argument('--workers',type=int,default=12)
    args=cli.parse_args()
    if not __debug__:cli.error('Run without -O so all checks execute.')
    main(args)
