"""Offline COCO val2017 overlap audit. Uses no detector or inference outputs."""
import argparse,csv,hashlib,io,json,mmap,struct
from pathlib import Path
from PIL import Image
from index8 import BASE,SRC,index,previous8
from check6 import slim_rows
from check7 import digest,flickr,sha,ANNOTATION_SHA
from split import ROOT,items

def audit(full=False,cache=None):
    _,_,paths,inst=previous8()
    if cache and cache.is_file():
        files,pixels=json.loads(cache.read_text())
        assert len(files)==len(pixels)==len(paths)
        assert set(files.values())==set(pixels.values())==set(paths)
        assert all(j is None or files.get(j)==i for i,(_,j)in paths.items())
    else:
        files,pixels=index(paths)
    print('Screened prior IDs, images',len(paths),len(files),flush=True)
    tags=[('train8nc',3200)]
    if full:tags.extend([('check8',300),('bgtest8',150)])
    for tag,n in tags:
        rows=0
        for r in slim_rows(tag):
            i=r['id']; rows+=1
            assert i not in paths
            p=Path(r['file'])
            jpg,rgb=digest(p,(r['width'],r['height']))
            assert jpg==r['sha256'] and jpg not in files and rgb not in pixels
            paths[i]=(p,jpg);files[jpg]=i;pixels[rgb]=i
            for g in r['gt']:
                assert g['id']not in inst
                inst.add(g['id'])
        assert rows==n
    photos={}
    with (ROOT/'person.json').open('rb')as fp,mmap.mmap(fp.fileno(),0,access=mmap.ACCESS_READ)as f:
        start=f.find(b'"images":');end=f.rfind(b']',start,f.find(b'"annotations":'))
        for r in items(f,start,end,b'{"license":'):
            if r['id'] in paths:photos[flickr(r['flickr_url'])]=r['id']
    assert len(photos)==len(paths)
    prior=len(paths);prior_hashes=len(pixels)
    rows=json.loads((ROOT/'val8.json').read_text())
    assert len(rows)==200
    ledger=BASE/'val8.csv'
    if ledger.exists():
        with ledger.open()as f:
            for row,m in zip(rows,csv.DictReader(f),strict=True):
                assert (row['id'],row['sha256'],row['license'],row['url'],row['flickr'],len(row['gt']),len(row['ignore']))==(
                    int(m['image_id']),m['sha256'],int(m['license_id']),m['url'],m['flickr'],int(m['n_instances']),int(m['n_ignore']))
    for r in rows:
        i=r['id'];fid=flickr(r['flickr'])
        assert i not in paths,('COCO ID',i)
        assert fid not in photos,('Flickr',i,photos.get(fid))
        assert r['license']in (4,5,7,8)and r['gt'] and '/val2017/'in r['url']
        p=Path(r['file']);raw=p.read_bytes()
        assert int(p.stem)==i and p.parent==ROOT/'val8'
        jpg=sha(raw)
        assert jpg==r['sha256'] and jpg not in files,('JPEG',i,files.get(jpg))
        with Image.open(io.BytesIO(raw)) as im:
            assert im.format=='JPEG' and im.size==(r['width'],r['height'])
            rgb=im.convert('RGB').tobytes()
            assert sha(rgb)==r['rgb']
            key=sha(struct.pack('>II',*im.size)+rgb)
        assert key not in pixels,('RGB',i,pixels.get(key))
        paths[i]=(p,jpg);files[jpg]=i;pixels[key]=i;photos[fid]=i
        for g in r['gt']:
            assert g['id']not in inst,('annotation',i,g['id'])
            inst.add(g['id'])
    print('No repeated COCO image IDs, target annotation IDs, Flickr photo IDs, JPEGs or size-prefixed RGB.')
    print('prior IDs, prior image hashes, validation images, validation targets, full',
          prior,prior_hashes,len(rows),sum(len(r['gt'])for r in rows),full)

if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--full',action='store_true',help='Include local check8 and bgtest8, never fetch.')
    parser.add_argument('--cache',type=Path,help='Optional fingerprints created by index8.py')
    if not __debug__:parser.error('Assertions required')
    opt=parser.parse_args()
    audit(opt.full,opt.cache)
