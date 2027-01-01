"""Rebuild the offline confirmation list for the frozen wide26 experiment.

Run python -B train/wide26/confirm.py --root data [--verify].
The 85 check10 images and the first 32 bgtest10 images were used in older
benchmarks. They are kept out of fitting and candidate selection in wide26.
Use COCO person_keypoints_train2017.json at data/train/person.json and
12-digit JPEG names under data/check10 and data/bgtest10.
"""
import argparse
import json
from pathlib import Path

from lists import ANNOTATION_SHA, cohorts, ledger, populate, reference, sha, verify_image

PORTABLE_SHA = 'cefeab9bf74dd1d6c42511886ae28a873bec1e01929a301952ad1264ded76e75'


def selection():
    people, controls = ledger('check10'), ledger('bgtest10')
    if len(people) != 85 or len(controls) != 150:
        raise ValueError('Unexpected v10 evaluation ledger length')
    rows = [reference(r, 'check10') for r in people]
    rows.extend(reference(r, 'bgtest10') for r in controls[:32])
    others = [r for split in cohorts().values() for r in split]
    for name in ('val8', 'check8', 'bgtest8', 'heldDev10', 'supplement10', 'train7nc'):
        others.extend(reference(r, name) for r in ledger(name))
    for col, key in enumerate(('COCO ID', 'JPEG SHA-256', 'Flickr ID')):
        values = {r[col] for r in rows}
        if len(values) != len(rows) or not values.isdisjoint(r[col] for r in others):
            raise ValueError(f'Confirmation split has duplicate or shared {key}')
    return rows


def build(root):
    rows = selection()
    by_id = {i: dict(id=i, file=str(root / folder / f'{i:012d}.jpg'))
             for i, _, _, folder in rows}
    populate(root / 'train' / 'person.json', ANNOTATION_SHA, by_id)
    for i, digest, _, folder in rows:
        row = by_id[i]
        if 'gt' not in row or 'ignore' not in row:
            raise ValueError(f'Missing COCO annotation for {i}')
        if folder == 'bgtest10' and (row['gt'] or row['ignore']):
            raise ValueError(f'Unexpected person annotation in control {i}')
        if folder == 'check10' and not any(b['standing'] for b in row['gt']):
            raise ValueError(f'No standing person in check10 image {i}')
        row['sha256'] = digest
    result = list(by_id.values())
    portable = [{k: v for k, v in row.items() if k != 'file'} for row in result]
    if sha(json.dumps(portable, separators=(',', ':')).encode()) != PORTABLE_SHA:
        raise ValueError('Changed confirmation images or annotations')
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--root', type=Path, required=True)
    parser.add_argument('--verify', action='store_true', help='also verify the 117 JPEG digests')
    args = parser.parse_args()
    if not __debug__:
        parser.error('Run without -O to enable the original ledger checks')
    root = args.root.resolve()
    rows = build(root)
    if args.verify:
        for row in rows:
            verify_image(row)
    path = root / 'confirm.json'
    content = json.dumps(rows, separators=(',', ':')) + '\n'
    if not path.exists():
        path.write_text(content, encoding='utf-8')
    elif path.read_text(encoding='utf-8') != content:
        raise ValueError(f'Different manifest already exists at {path}')
    print('confirm', len(rows), 'images,', sum(len(r['gt']) for r in rows), 'people,',
          sum(not r['gt'] for r in rows), 'backgrounds')


if __name__ == '__main__':
    main()
