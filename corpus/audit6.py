"""Independent, read-only replay audit. No model inference or visual review."""
import json, hashlib, os, struct
from pathlib import Path
from PIL import Image

ROOT=Path(os.environ.get('PEOPLE_ROOT','/tmp/peopledata'))
def audit(tags=('set','final','check3','dev4','check4','train5','dev5','check5','empty5','neg6','train6','bgdev6','check6','bgtest6')):
    image_id, object_id, jpeg, pixels, photos = set(), set(), set(), set(), set()
    summary=[]
    for split in tags:
        rows=json.loads((ROOT/(split+'.json')).read_text())
        for r in rows:
            uid=r['id']
            attr=r['flickr'].split('/')[-1].split('_')[0]
            assert uid not in image_id and attr not in photos, ('repeat ID',uid)
            image_id.add(uid);photos.add(attr)
            for g in r['gt']:
                assert g['id'] not in object_id, ('repeat annotation',g['id'])
                object_id.add(g['id'])
            f=Path(r['file'])
            sha=hashlib.sha256(f.read_bytes()).hexdigest()
            assert sha==r['sha256'] and sha not in jpeg,('JPEG duplicate/change',uid)
            jpeg.add(sha)
            with Image.open(f) as im:
                checksum=hashlib.sha256(struct.pack('>II',*im.size))
                checksum.update(im.convert('RGB').tobytes())
                value=checksum.digest()
                assert value not in pixels,('RGB duplicate',uid)
                pixels.add(value)
        summary.append((split,len(rows),sum(len(r['gt']) for r in rows),sum(len(r['ignore']) for r in rows)))
        print(*summary[-1],flush=True)
    print('total photos, annotations, byte digests, pixel digests, Flickr IDs',
          len(image_id),len(object_id),len(jpeg),len(pixels),len(photos))
    old_train={p for p in (ROOT/'train').glob('*.jpg') if int(p.stem) not in image_id}
    # Some original runs prefetched an extra 16, excluded from all data.
    if old_train:
        assert len(old_train)<=16
        for f in old_train:
            checksum=hashlib.sha256(f.read_bytes()).hexdigest()
            assert checksum not in jpeg
            with Image.open(f) as im:
                pixel=hashlib.sha256(struct.pack('>II',*im.size))
                pixel.update(im.convert('RGB').tobytes())
                assert pixel.digest() not in pixels
        print("Prefetched outside of active sets, checked JPEG and RGB",len(old_train),flush=True)
    return summary
if __name__=='__main__':
    out=audit()
    assert sum(s[1] for s in out)==7354
    assert json.loads((ROOT/'neg6.partial.json').read_text()) == json.loads((ROOT/'neg6.json').read_text())[:300]

