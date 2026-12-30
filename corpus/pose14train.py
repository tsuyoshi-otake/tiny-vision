"""Rebuild pose13.json from the 1,113 CC BY-NC train2017 photos used for fitting.

Set PEOPLE_ROOT to a directory containing person.json. The default fetches missing
JPEGs and verifies all images. --verify is offline. --annotations-only writes
the same JSON without requiring any images. See corpus/TRAIN8NC.md for credits.
"""
import argparse
import json
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from check8 import ANNOTATION_SHA, HEADER, HERE, TRAIN8NC_CSV_SHA, acquire, csv_text, flickr, sha
from pose11 import populate
from replay11 import ledger
from split import ROOT

MANIFEST_SHA = '22f1dff45927e4f469dc6f5e3f1144b97dbacd42458336e2135aabc000ecee8a'
PORTABLE_SHA = '3284fa7273a8d81e97c3d9e13a58ca51f42a3868887b2db99ed8629d474cc17d'


def subset():
    assert sha((HERE / 'train8nc.csv').read_bytes()) == TRAIN8NC_CSV_SHA
    # 1-based data rows successfully downloaded before a service interruption.
    data = ledger('train8nc')
    rows = data[:1109] + [data[i-1] for i in (1113, 1115, 1144, 1148)]
    assert sha(csv_text([HEADER, *rows]).encode()) == MANIFEST_SHA
    assert all(r[4] == '2' for r in rows)
    ids, hashes, photos = ({r[0] for r in rows}, {r[1] for r in rows}, {flickr(r[6]) for r in rows})
    assert len(ids) == len(hashes) == len(photos) == 1113
    # All dev11 sources, previous controls and evaluation cohorts.
    exclude = ('manifest dev4 dev5 bgdev6 check3 check4 check5 check6 check7 check8 check9 '
               'check10 val8 bgtest6 bgtest7 bgtest8 bgtest9 bgtest10 empty5 supplement10 heldDev10')
    for name in exclude.split():
        for r in ledger(name):
            assert r[0] not in ids and r[1] not in hashes and flickr(r[6]) not in photos
    for _, i, jpeg, _, photo in ledger('poses10'):
        assert i not in ids and jpeg not in hashes and int(photo) not in photos
    return rows


def restore(entry, ref, verify):
    # Keep acquire()'s temporary fields out of the JSON.
    item = dict(entry, url=ref[5].replace('http://', 'https://', 1))
    jpeg, rgb, source = acquire(item, verify)
    assert jpeg == ref[1], entry['id']
    if source != Path(entry['file']):
        source.replace(entry['file'])
    return rgb


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument('--verify', action='store_true', help='check existing images and JSON offline')
    mode.add_argument('--annotations-only', action='store_true', help='skip all JPEG handling')
    parser.add_argument('--workers', type=int, default=8)
    args = parser.parse_args()
    if not __debug__:
        parser.error('Run without -O so checks execute')
    rows = subset()
    folder = (ROOT / 'train').resolve()
    entries = [dict(id=int(r[0]), file=str(folder / f'{int(r[0]):012d}.jpg')) for r in rows]
    populate(ROOT / 'person.json', ANNOTATION_SHA, {r['id']: r for r in entries})
    for entry, ref in zip(entries, rows, strict=True):
        upright = sum(g['standing'] for g in entry['gt'])
        ignored = len(entry['gt']) + len(entry['ignore']) - upright
        assert (upright, ignored) == (int(ref[2]), int(ref[3])), entry['id']
    portable = [{k: v for k, v in row.items() if k != 'file'} for row in entries]
    assert sha(json.dumps(portable, separators=(',', ':')).encode()) == PORTABLE_SHA
    if not args.annotations_only:
        if not args.verify:
            folder.mkdir(exist_ok=True)
        with ThreadPoolExecutor(args.workers) as pool:
            rgb = set(pool.map(lambda e, r: restore(e, r, args.verify), entries, rows))
        assert len(rgb) == len(rows)
    output = ROOT / 'pose13.json'
    content = json.dumps(entries, separators=(',', ':')) + '\n'
    if args.verify or output.exists():
        assert output.read_text() == content, output
    else:
        output.write_text(content)
    print(output, len(entries), 'images,', sum(len(r['gt']) for r in entries), 'people')


if __name__ == '__main__':
    main()
