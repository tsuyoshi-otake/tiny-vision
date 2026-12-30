"""Two consecutive, non-overlapping 500-photo research samples, without model inference."""
import argparse
import hashlib
import json
import mmap
from collections import defaultdict
from pathlib import Path
from types import SimpleNamespace

import check10
from check10 import prev, ROOT
from split import items, valid

HERE = Path(__file__).resolve().parent
SEED = 'tiny-vision-v10-supplementary-v1/'
SPLITS = ('supplement10', 'heldDev10')
COUNT = 500
POOL = 5122
ANNOTATIONS = 262465
MAIN_SHA = '62c6d04208297b0b993e9c4ec55e87c65154c924295f92411784c44f84f0ddec'
DROP_SHA = 'f3ce21a6c094e1ccd4c3c401bc7eeeca5a84b6ee31b6fe6daaee0c19bb6efb12'


def rank(i):
    return hashlib.sha256(f'{SEED}{i}'.encode()).digest()


def outputs(name, rows, excluded):
    return {
        ROOT/(name+'.json'): json.dumps(rows, separators=(',', ':')),
        HERE/(name+'.csv'): prev.csv_text([prev.HEADER] + list(map(prev.ledger_row, rows))),
        HERE/('excluded-'+name+'.csv'): prev.csv_text([prev.DROP_HEADER] + excluded),
    }


def save(data, verify):
    for path, text in data.items():
        if verify or path.exists():
            assert path.read_bytes() == text.encode(), path
    if not verify:
        for path, text in data.items():
            if path.exists():
                continue
            tmp = path.with_suffix(path.suffix+'.part')
            tmp.write_bytes(text.encode())
            tmp.replace(path)


def prepare():
    # Replay the large old index only once. Verify the main set offline and add
    # its fingerprints before fetching any supplementary or development image.
    assert prev.sha((HERE/'check10.csv').read_bytes()) == MAIN_SHA
    assert prev.sha((HERE/'excluded-check10.csv').read_bytes()) == DROP_SHA
    order, index, poses = check10.prepare()
    groups = [('check10', check10.tail(order, poses), None)]
    bg_paths = [ROOT/'bgtest10.json', HERE/'bgtest10.csv', HERE/'excluded-bgtest10.csv']
    if any(f.exists() for f in bg_paths) or (ROOT/'bgtest10').is_dir():
        assert all(f.exists() for f in bg_paths), 'Complete the background control first'
        stream = check10.check9.candidates(order['bgtest8'], 'bgtest10', 1880)
        groups.append(('bgtest10', stream, 150))
    offline = SimpleNamespace(verify=True, workers=1)
    for name, stream, limit in groups:
        rows, dropped = check10.consume(name, stream, index, poses, offline, limit)
        save(outputs(name, rows, dropped), True)
    return index


def parts(ann):
    if valid(ann):
        return [list(zip(p[::2], p[1::2])) for p in ann['segmentation'] if len(p) >= 6]
    return []


def catalog(index):
    # Store byte offsets, not all 5,122 photos' polygons. Only materialize
    # annotations for the current candidate. The COCO metadata file is pinned.
    paths, photos = index[:2]
    records, offsets, eligible = {}, defaultdict(list), set()
    with (ROOT/'person.json').open('rb') as fp:
        assert hashlib.file_digest(fp, 'sha256').hexdigest() == prev.ANNOTATION_SHA
        with mmap.mmap(fp.fileno(), 0, access=mmap.ACCESS_READ) as data:
            start, middle = data.find(b'"images":'), data.find(b'"annotations":')
            for j, r in enumerate(items(data, start, data.rfind(b']', start, middle), b'{"license":')):
                if j % 4096 == 0 and hasattr(data, 'madvise'):
                    data.madvise(mmap.MADV_DONTNEED)
                i = r['id']
                if r['license'] == 1 and i not in paths and prev.flickr(r['flickr_url']) not in photos:
                    records[i] = (r['file_name'], r['width'], r['height'], r['flickr_url'], r['coco_url'])
            tag = b'{"segmentation":'
            lo = data.find(tag, middle)
            end = data.rfind(b']', lo, data.find(b'"categories":', lo))
            count = 0
            while 0 <= lo < end:
                hi = data.find(b',' + tag, lo+1, end)
                if hi < 0:
                    hi = end
                ann = json.loads(data[lo:hi].rstrip(b' \n,'))
                i = ann['image_id']
                if i in records:
                    offsets[i].append((lo, hi))
                    if i not in eligible and parts(ann):
                        eligible.add(i)
                count += 1
                if count % 4096 == 0 and hasattr(data, 'madvise'):
                    data.madvise(mmap.MADV_DONTNEED)
                lo = hi+1
            assert count == ANNOTATIONS
    assert len(eligible) == POOL, 'Unexpected candidate pool'
    return [(i, records[i], offsets[i]) for i in sorted(eligible, key=rank)]


def candidates(table, name, first):
    with (ROOT/'person.json').open('rb') as f:
        for j in range(first, len(table)):
            i, (file, width, height, flickr, url), offsets = table[j]
            gt, ignore = [], []
            for lo, hi in offsets:
                f.seek(lo)
                a = json.loads(f.read(hi-lo).rstrip(b' \n,'))
                assert a['image_id'] == i
                box = dict(zip('xywh', a['bbox']))
                ps = parts(a)
                if ps:
                    box.update(id=a['id'], poly=max(ps, key=len), polys=ps,
                               keypoints=a['keypoints'], area=a['area'])
                    gt.append(box)
                else:
                    ignore.append(box)
            assert gt
            yield j+1, dict(name=Path(file).stem, id=i, width=width, height=height, license=1,
                            flickr=flickr, url=url, gt=gt, ignore=ignore, file=str(ROOT/name/file))


def main(args):
    index = prepare()
    table = catalog(index)
    cursor = 0
    result, ranges = {}, []
    for name in SPLITS:
        stream = candidates(table, name, cursor)
        # The same mutable index carries all hashes from the first set into
        # the next. Never let development replace an image from the holdout.
        rows, drops = check10.consume(name, stream, index, {}, args, COUNT)
        stream.close()
        stop = cursor + len(rows) + len(drops)
        dropped_ranks = {r[1] for r in drops}
        assert len(dropped_ranks) == len(drops)
        assert [r['id'] for r in rows] == [table[j][0] for j in range(cursor, stop)
                                           if j+1 not in dropped_ranks]
        assert all(r['license'] == 1 for r in rows)
        assert all(r[3] in ('JPEG','RGB','poseRGB','Flickr') for r in drops)
        ranges.append((name,cursor+1,stop,len(drops)))
        result.update(outputs(name,rows,drops))
        cursor = stop
    save(result,args.verify)
    for name, first, last, dropped in ranges:
        print(name, 'ranks', first, 'through', last, 'accepted', COUNT, 'duplicates', dropped,
              'ledger SHA256', prev.sha(result[HERE/(name+'.csv')].encode()), flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument('--fetch', action='store_true')
    mode.add_argument('--verify', action='store_true')
    parser.add_argument('--workers', type=int, choices=range(1,5), default=1)
    if not __debug__:
        parser.error('Use python without -O.')
    main(parser.parse_args())
