"""Freeze and audit the continuation of the v6-v8 COCO sequence; no inference."""
import argparse
import csv
import json
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import check8 as prev
from check6 import slim_rows
from split import ROOT

HERE = Path(__file__).resolve().parent
PRIOR = {
    'check8': 'fb94dd348ae7310397cc9517282d7e4ae206dcafc1591e7d03434b17e024f601',
    'bgtest8': 'c00eb199ab73d592b8b17d80a8a40409a40591d291c070812436315e864e3f06',
    'val8': 'ab5fcff137cbe0c63b2d2ee264c9a466505f2506af7511a37c89128a674355eb',
    'excluded8': 'd4133795e9981bc96c552783ebbead433076265c9fe34a40295533201e56515c',
}
# Previous END (1-based), image count to use, total number of fixed ranks.
SLICES = [('check9', 'check8', 1651, 300, 2043), ('bgtest9', 'bgtest8', 1730, 150, 14223)]


def ledger(name):
    f = prev.HERE / (name + '.csv')
    assert prev.sha(f.read_bytes()) == PRIOR[name]
    with f.open(newline='') as stream:
        return list(csv.DictReader(stream))


def register(row, paths, photos, ann):
    i = row['id']
    fid = prev.flickr(row['flickr'])
    assert i not in paths and fid not in photos
    photos[fid] = i
    paths[i] = (Path(row['file']), row['sha256'])
    for g in row['gt']:
        assert g['id'] not in ann
        ann.add(g['id'])


def prepare():
    before, ids, paths, ann = prev.previous(ROOT, prev.HERE/'train8nc.csv')
    order, photos = prev.sequence(ROOT, before, ids, paths)
    entries = ledger('excluded8')
    assert len(entries) == 1
    dupe, = entries
    assert (dupe['split'], dupe['rank_1based'], dupe['reason']) == ('check8', '1534', 'JPEG')
    for name, old, last, count, pool in SLICES:
        table = ledger(old)
        assert len(table) == count
        for r, line in zip(slim_rows(old), table, strict=True):
            rank, source = next(order[old])
            if (old, rank) == (dupe['split'], int(dupe['rank_1based'])):
                assert source['id'] == int(dupe['image_id'])
                photos.setdefault(prev.flickr(source['flickr']), source['id'])
                rank, source = next(order[old])
            assert json.loads(json.dumps(source)) == {k: v for k, v in r.items() if k != 'sha256'}
            assert [str(v) for v in prev.ledger_row(r)] == [line[k] for k in prev.HEADER]
            register(r, paths, photos, ann)
        assert rank == last
    table = ledger('val8')
    assert len(table) == 200
    for r, line in zip(json.loads((ROOT/'val8.json').read_text()), table, strict=True):
        assert [str(v) for v in prev.ledger_row(r)] == [line[k] for k in prev.HEADER]
        register(r, paths, photos, ann)
    assert len(paths) == 14070
    # The 16 prefetched JPEGs outside the old training and scoring manifests
    # were all present in the original run. Preserve those fingerprints even
    # on fresh replays that only retrieved the earlier public manifests.
    extra = HERE/'prefetched9.csv'
    assert prev.sha(extra.read_bytes()) == '53dde9a7b55642b2f948503ac4fedca5cd9b75690e31469abbdc3aabc020ffae'
    with extra.open() as f:
        prefetched = {int(r['image_id']): (r['sha256'],r['rgb_sha256']) for r in csv.DictReader(f)}
    assert len(prefetched) == 16
    assert set(prefetched) == {i for i,(_,expected) in paths.items() if expected is None}
    files = {}
    pixels = {}
    for i, (path, expected) in paths.items():
        if expected is None:
            byte, pix = prefetched[i]
            if path.is_file():
                assert prev.digest(path) == (byte, pix), path
        else:
            byte, pix = prev.digest(path)
            assert expected == byte, path
        assert byte not in files and pix not in pixels
        files[byte] = i
        pixels[pix] = i
    assert files[dupe['sha256']] == pixels[dupe['rgb_sha256']] == int(dupe['matched_id'])
    assert int(dupe['image_id']) not in paths
    paths[int(dupe['image_id'])] = None
    print('Prior images 14070, JPEG/RGB pairs checked', len(files), 'plus one excluded rank', flush=True)
    return order, paths, photos, ann, files, pixels


def candidates(stream, name, start):
    for expected, (rank, row) in enumerate(stream, start + 1):
        assert rank == expected
        row['file'] = str(ROOT/name/Path(row['file']).name)
        yield rank, row


def main(args):
    order, paths, photos, ann, files, pixels = prepare()
    out = {}
    dropped = []
    with ThreadPoolExecutor(max_workers=args.workers) as workers:
        for name, old, last, count, pool in SLICES:
            rows = []
            stream = candidates(order[old], name, last)
            folder = ROOT/name
            if not args.verify:
                folder.mkdir(exist_ok=True)
            while len(rows) < count:
                tasks = []
                for _ in range(count-len(rows)):
                    rank, row = next(stream)
                    assert row['id'] not in paths
                    tasks.append((rank, row, workers.submit(prev.acquire, row, args.verify)))
                for rank, r, job in tasks:  # Always consume in the prescribed order.
                    byte, pix, incoming = job.result()
                    i = r['id']
                    fid = prev.flickr(r['flickr'])
                    reason, match = next(((k, m) for k, m in [('JPEG', files.get(byte)),
                        ('RGB', pixels.get(pix)), ('Flickr', photos.get(fid))] if m is not None), (None, None))
                    if match is not None:
                        dropped.append([name, rank, i, reason, match, byte, pix])
                        continue
                    if incoming != Path(r['file']):
                        assert not args.verify and not Path(r['file']).exists()
                        incoming.replace(r['file'])
                    register(r, paths, photos, ann)
                    files[byte] = pixels[pix] = i
                    rows.append(r)
            assert len(rows) == count
            assert set(folder.glob('*.jpg')) == {Path(r['file']) for r in rows}
            out[HERE/(name+'.csv')] = prev.csv_text([prev.HEADER] + list(map(prev.ledger_row, rows)))
            out[ROOT/(name+'.json')] = json.dumps(rows, separators=(',', ':'))
            print(name, 'images', count, 'ranks', last+1, 'through', rank, 'remaining ranks', pool-rank, flush=True)
    out[HERE/'excluded9.csv'] = prev.csv_text([prev.DROP_HEADER] + dropped)
    for path, text in out.items():
        if args.verify or path.exists():
            assert path.read_bytes() == text.encode(), path
    if not args.verify:
        for path, text in out.items():
            if not path.exists():
                tmp = path.with_suffix(path.suffix+'.part')
                tmp.write_bytes(text.encode())
                tmp.replace(path)
    print('Verified', sum(n for _,_,_,n,_ in SLICES), 'new JPEGs and RGBs. Exclusions:', len(dropped))
    print('No repeated COCO image IDs, target annotation IDs, Flickr photo IDs, JPEGs or size-prefixed RGB.')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument('--fetch', action='store_true')
    mode.add_argument('--verify', action='store_true')
    parser.add_argument('--workers', type=int, default=8)
    opts = parser.parse_args()
    if not __debug__:
        parser.error('Run without -O.')
    main(opts)
