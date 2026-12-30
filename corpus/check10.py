"""Consume all remaining v4-eligible train2017 ranks, independent of detector output."""
import argparse
import csv
import json
import os
import sys
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

HERE = Path(__file__).resolve().parent
corpus = HERE if (HERE/'check9.py').exists() else HERE.parent/'pages'/'corpus'
sys.path.insert(0, os.environ.get('CORPUS', str(corpus)))
import check9
from check9 import prev, ROOT, slim_rows

PRIOR = {
    'check9': 'bf5fb7cd9171e8028ba8b24c86fa681da4d456bceb3109288e339767825f3c72',
    'bgtest9': 'bf0647ce569f459cddd63baf7751cd0dc7289921f914214a5dccf41679af2f0f',
    'excluded9': '1e2afb212f6b004f9a8036ceff0308c40b307e0ffc8af383e39a62a03932eb3e',
    'excluded7nc': 'eb323e6cac6a40ca0dc7d85010f4e220390a851589c4458731dda88a7dcaa1e6',
    'excluded_rgb7nc': '677c5f89907806df646861d6f7e1976955832933ba53bc15612f489a715c91d0',
    'excluded8nc': '0073d05c032e4420cd50903d29fc98c78c7e1d1e0c1fb2cb6cd7c40c0a7b9f72',
    'poses10': 'bdfc15066aa86c1fdd30f4829e73409fd8a9e31210c69df44330e8c372c2e7bd',
}
TAIL = '3fe90ba634340d3fabfd7ce89af6eaff014b8a091e17c5436a75b240f5ea9a38'


def ledger(name):
    base = HERE if name == 'poses10' else check9.HERE
    f = base/(name+'.csv')
    assert prev.sha(f.read_bytes()) == PRIOR[name], f
    with f.open(newline='') as stream:
        return list(csv.DictReader(stream))


def prepare():
    order, paths, photos, ann, files, pixels = check9.prepare()
    assert not ledger('excluded9')
    for name, old, last, count, _ in check9.SLICES:
        table = ledger(name)
        assert len(table) == count
        stream = check9.candidates(order[old], name, last)
        for row, line in zip(slim_rows(name), table, strict=True):
            rank, source = next(stream)
            assert json.loads(json.dumps(source)) == {k:v for k,v in row.items() if k != 'sha256'}
            assert [str(x) for x in prev.ledger_row(row)] == [line[k] for k in prev.HEADER]
            byte, pix = prev.digest(Path(row['file']), (row['width'],row['height']))
            assert row['sha256'] == byte and byte not in files and pix not in pixels
            check9.register(row, paths, photos, ann)
            files[byte] = pixels[pix] = row['id']
        assert rank == last + count
    assert len(paths) == 14521  # 14,520 screened plus the v8 rejection
    for name in ('excluded7nc', 'excluded_rgb7nc', 'excluded8nc'):
        for row in ledger(name):
            i = int(row.get('excluded_id') or row['image_id'])
            assert i not in paths
            paths[i] = None
            photos.setdefault(prev.flickr(row['flickr']), i)
            files.setdefault(row.get('jpeg_sha256') or row['sha256'], i)
    assert len(paths) == 14525
    poses = {}
    # These six ledgers were generated with sha256(im.convert('RGB').tobytes()).
    # Keep this namespace separate from the older size-prefixed RGB digests.
    plain = {}
    for r in ledger('poses10'):
        i, fid = int(r['image_id']), int(r['flickr_id'])
        assert i not in paths and fid not in photos
        assert r['sha256'] not in files
        poses[i] = r['split']
        paths[i] = None
        photos[fid] = files[r['sha256']] = i
        plain.setdefault(r['rgb_sha256_no_size'],i)
    assert len(poses) == 1060 and len(paths) == 15585
    assert Counter(poses.values()) == dict(devsmall=75, devseat=75, fitsmall=180,
                                           fitseat=490, evalsmall=120, evalseat=120)
    return order, (paths, photos, ann, files, pixels, plain), poses


def tail(order, poses):
    rows = list(check9.candidates(order['check8'], 'check10', 1951))
    assert [j for j,_ in rows] == list(range(1952,2044))
    ids = [r['id'] for _,r in rows]
    assert prev.sha(''.join(f'{i}\n' for i in ids).encode()) == TAIL
    assert Counter(poses[i] for i in ids if i in poses) == dict(fitseat=5,devsmall=1,evalsmall=1)
    return rows


def acquire(row, verify):
    from PIL import Image
    # Rejected pixel duplicates remain in the staging directory for offline checks.
    path = Path(row['file'])
    staged = ROOT/('.'+path.parent.name+'-pending')/path.name
    if verify and not path.exists() and staged.exists():
        byte, pix = prev.digest(staged, (row['width'],row['height']))
        row['sha256'] = byte
        incoming = staged
    else:
        byte, pix, incoming = prev.acquire(row, verify)
    with Image.open(incoming) as im:
        plain = prev.sha(im.convert('RGB').tobytes())
    return byte, pix, plain, incoming


def consume(name, stream, index, poses, args, cap=None):
    paths, photos, ann, files, pixels, plain = index
    folder = ROOT/name
    if not args.verify:
        folder.mkdir(exist_ok=True)
    rows, dropped = [], []
    source = iter(stream)
    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        while cap is None or len(rows) < cap:
            tasks = []
            for _ in range(min(args.workers, cap-len(rows)) if cap else args.workers):
                item = next(source, None)
                if item is None:
                    break
                rank, r = item
                i, fid = r['id'], prev.flickr(r['flickr'])
                if i in paths:
                    dropped.append([name,rank,i,poses.get(i,'ID'),i,'',''])
                elif fid in photos:
                    dropped.append([name,rank,i,'Flickr',photos[fid],'',''])
                else:
                    tasks.append((rank,r,pool.submit(acquire,r,args.verify)))
            for rank, r, job in tasks:
                byte, pix, raw, incoming = job.result()
                i, fid = r['id'], prev.flickr(r['flickr'])
                checks = [('JPEG',files.get(byte)), ('RGB',pixels.get(pix)),
                          ('poseRGB',plain.get(raw)), ('Flickr',photos.get(fid))]
                reason, matched = next(((k,m) for k,m in checks if m is not None), (None,None))
                if matched is not None:
                    dropped.append([name,rank,i,reason,matched,byte,pix])
                    continue
                target = Path(r['file'])
                if incoming != target:
                    assert not args.verify and not target.exists()
                    incoming.replace(target)
                check9.register(r, paths, photos, ann)
                files[byte] = pixels[pix] = i
                rows.append(r)
            if item is None:
                break
    assert len(rows) == cap if cap else len(rows)+len(dropped) == 92
    assert {Path(r['file']) for r in rows} == set(folder.glob('*.jpg'))
    return rows, sorted(dropped,key=lambda x:x[1])


def main(args):
    order, index, poses = prepare()
    streams = [('check10',tail(order,poses),None)]
    if args.background:
        streams.append(('bgtest10',check9.candidates(order['bgtest8'],'bgtest10',1880),150))
    for name, stream, cap in streams:
        rows, dropped = consume(name,stream,index,poses,args,cap)
        outputs = {
            ROOT/(name+'.json'): json.dumps(rows,separators=(',',':')),
            HERE/(name+'.csv'): prev.csv_text([prev.HEADER]+list(map(prev.ledger_row, rows))),
            HERE/('excluded-'+name+'.csv'): prev.csv_text([prev.DROP_HEADER]+dropped),
        }
        for path, text in outputs.items():
            if path.exists() or args.verify:
                assert path.read_bytes() == text.encode(), path
        if not args.verify:
            for path,text in outputs.items():
                if path.exists():
                    continue
                tmp = path.with_suffix(path.suffix+'.part')
                tmp.write_bytes(text.encode())
                tmp.replace(path)
        print(name,'verified images',len(rows),'excluded',len(dropped),flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument('--fetch',action='store_true')
    mode.add_argument('--verify',action='store_true')
    parser.add_argument('--background',action='store_true',help='Also reserve a separate background control.')
    parser.add_argument('--workers',type=int,default=4,choices=range(1,13))
    if not __debug__:
        parser.error('Use python without -O.')
    main(parser.parse_args())
