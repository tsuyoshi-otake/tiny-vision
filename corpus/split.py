"""Read COCO 2017 training landmarks only. Select upright, well-supported person instances."""
import json, mmap, hashlib, collections, os
from pathlib import Path
ROOT = Path(os.environ.get('PEOPLE_ROOT', '/tmp/peopledata'))
MIRROR = 'https://huggingface.co/datasets/merve/coco/resolve/main/annotations/person_keypoints_train2017.json'

def items(f, start, end, tag):
    i = f.find(tag, start, end)
    while i >= 0:
        j = f.find(b',' + tag, i + 1, end)
        if j < 0:
            j = end
        yield json.loads(f[i:j].rstrip(b' \n,'))
        i = f.find(tag, j, end)

def valid(a):
    x, y, w, h = a['bbox']
    if not (h >= 75 and 0.19 <= w / h <= 0.7 and (0.245 <= a['area'] / w / h <= 0.95) and (not a['iscrowd']) and (a['num_keypoints'] >= 7)):
        return False
    p = a['keypoints']

    def mean(inds):
        q = [p[3 * i + 1] for i in inds if p[i * 3 + 2] > 0]
        return sum(q) / len(q) if len(q) else None
    s = mean((5, 6))
    l = mean((11, 12))
    m = mean((15, 16))
    return s is not None and l is not None and (m is not None) and (m - s > 0.52 * h) and (0.095 * h < l - s < 0.5 * h) and (m - l > 0.23 * h)

def write():
    with open(ROOT / 'person.json', 'rb') as fp, mmap.mmap(fp.fileno(), 0, access=mmap.ACCESS_READ) as f:
        assert len(f) == 238884731, len(f)
        mark = f.find(b'"annotations":')
        start = f.find(b'"images":')
        licences = json.loads(f[:start].rstrip(b', \r\n') + b'}')
        licences['annotation_source'] = MIRROR
        licences['annotation_file_sha256'] = hashlib.sha256(f).hexdigest()
        reference = json.loads(Path(__file__).with_name('source.json').read_text())
        if licences['annotation_file_sha256'] != reference['annotation_file_sha256']:
            raise ValueError('Unexpected annotation digest')
        (ROOT / 'source.json').write_text(json.dumps(licences, indent=2))
        records = {r['id']: r for r in items(f, start, f.rfind(b']', start, mark), b'{"license":')}
        print('images', len(records), flush=True)
        a0 = f.find(b'{"segmentation":', mark)
        a1 = f.find(b'"categories":', a0)
        a1 = f.rfind(b']', a0, a1)
        elig = collections.defaultdict(list)
        ig = collections.defaultdict(list)
        for a in items(f, a0, a1, b'{"segmentation":'):
            box = dict(zip(('x', 'y', 'w', 'h'), a['bbox']))
            if valid(a):
                ps = [list(zip(poly[::2], poly[1::2])) for poly in a['segmentation'] if len(poly) >= 6]
                if not ps:
                    continue
                box.update(id=a['id'], poly=max(ps, key=len), polys=ps, keypoints=a['keypoints'], area=a['area'])
                elig[a['image_id']].append(box)
            else:
                ig[a['image_id']].append(box)
        print('people', sum(map(len, elig.values())), 'counts', collections.Counter(map(len, elig.values())), flush=True)
        rank = sorted(elig, key=lambda i: (-len(elig[i]), int(records[i]['license'] not in [4, 5, 7, 8]), -sum((g['h'] for g in elig[i])), i))
        data = []
        for i in rank[:6200]:
            r = records[i]
            data.append(dict(name=r['file_name'].split('.')[0], id=i, width=r['width'], height=r['height'], license=r['license'], flickr=r['flickr_url'], url=r['coco_url'], file=str(ROOT / 'train' / r['file_name']), gt=elig[i], ignore=ig[i]))
        (ROOT / 'pool-long.json').write_text(json.dumps(data, separators=(',', ':')))
if __name__ == '__main__':
    write()
