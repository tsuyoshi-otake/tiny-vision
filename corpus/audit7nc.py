"""Deduplication only: no detector, training, visualization, or metric computation."""
from pathlib import Path
import struct,json,hashlib,csv,sys,os,time
from PIL import Image
from train7nc import ROOT,SRC,LABEL,hard,photo,prev
from check6 import slim_rows
from collections import Counter

def digest(f):
    with Image.open(f)as im:
        assert im.format=='JPEG'
        sha=hashlib.sha256(struct.pack('>II',*im.size))
        sha.update(im.convert('RGB').tobytes())
        return sha.digest()

def run(wait=False):
    before,sha=prev()
    pixel=set();flickr=set();inst=set();ids=set()
    for tag in ('set','final','check3','dev4','check4','train5','dev5','check5','empty5','neg6','train6','bgdev6','check6','bgtest6'):
        for row in slim_rows(tag):
            f=Path(row['file'])
            ids.add(row['id'])
            assert int(f.stem)==row['id'] and row['id'] in before
            pixel.add(digest(f))
            inst.update(g['id']for g in row['gt'])
            flickr.add(photo(row['flickr']))
    assert len(ids)==len(flickr)==len(pixel)==7354 and len(inst)==12516
    for f in (ROOT/'train').glob('*.jpg'):
        if int(f.stem) in before-ids:pixel.add(digest(f))
    print('Previous active IDs',len(ids),'including additional prefetch RGBs',len(pixel),'JPEGs',len(sha),flush=True)
    deadline=time.time()+900
    while not (ROOT/(LABEL+'.json')).exists()and wait and time.time()<deadline:time.sleep(1)
    tally=Counter();stored=0
    all_ids=set()
    with (SRC/(LABEL+'.csv')).open()as manifest:
        for j,(a,b) in enumerate(zip(slim_rows(LABEL),csv.DictReader(manifest),strict=True)):
            f=Path(a['file'])
            assert int(b['image_id'])==a['id']==int(f.stem)
            assert f==ROOT/LABEL/(a['name']+'.jpg')
            assert int(b['license_id'])==a['license']==2
            assert a['id'] not in before and a['id'] not in all_ids
            assert a['url']==b['url'] and a['flickr']==b['flickr']
            assert photo(a['flickr']) not in flickr
            all_ids.add(a['id']);flickr.add(photo(a['flickr']))
            raw=hashlib.sha256(f.read_bytes()).hexdigest()
            assert a['sha256']==b['sha256']==raw and raw not in sha
            p=digest(f)
            assert p not in pixel
            sha.add(raw);pixel.add(p)
            assert a['gt'] and int(b['n_instances'])==len(a['gt']) and int(b['n_ignore'])==len(a['ignore'])
            H=a['height'];W=a['width']
            assert any(hard(g,H)for g in a['gt'])==(j%2==0)
            stored+=f.stat().st_size
            tally['ignore']+=len(a['ignore'])
            for g in a['gt']:
                assert g['id'] not in inst
                inst.add(g['id'])
                assert g['polys'] and len(g['keypoints'])==51
                x,y,w,h=[g[z]for z in ['x','y','w','h']]
                tally['valid']+=1
                tally['small']+=h<H*.25
                tally['upper']+=y+.5*h<H*.4
                tally['small_or_upper']+=hard(g,H)
                tally['edge']+=min(x,y,W-x-w,H-y-h)<10
                tally['extreme']+=(w/h<.25 or w/h>=.60)
    assert len(all_ids)==2400 and tally['valid']>=2400
    print('new IDs, JPEG bytes, all active Flickr IDs, new target counts',len(all_ids),stored,len(flickr),dict(tally),flush=True)
    print('No duplicate COCO IDs, annotation IDs, Flickr IDs, JPEGs or decoded RGB images.')
if __name__=='__main__':
    run('--wait' in sys.argv)
