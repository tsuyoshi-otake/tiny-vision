"""Rebuild a historical v9 comparison split offline, without fitting or scoring.

Run python -B train/tail27/extra.py --root data [--verify] from the repo root.
The inputs are train/person.json (COCO person_keypoints_train2017.json) and
extra27/{check9,bgtest9}/<12-digit image ID>.jpg under the supplied data root.
The output is tail/extra.json. This is a separate check for wide26 and tail27.
The images were used by the original v9 benchmark.
"""
import argparse
import json
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'wide26'))
from confirm import selection as confirm_selection
from lists import ANNOTATION_SHA, cohorts, ledger, populate, reference, sha, verify_image

# The portable digest covers labels and JPEG hashes, excluding local paths.
PORTABLE_SHA = 'd8c747335ffa22e29cc113af061c2becc0f622f2c738b42c1f25397e1e9e6fd7'


def selection():
    # Fixed ledger prefixes put the control share at 100/370, close to the
    # 168/617 development and 32/117 confirmation shares. Never replace a row.
    people, controls = ledger('check9'), ledger('bgtest9')
    if len(people) != 300 or len(controls) != 150:
        raise ValueError('Unexpected v9 ledger sizes')
    rows = [reference(r, 'check9') for r in people[:270]]
    rows.extend(reference(r, 'bgtest9') for r in controls[:100])
    others = [r for split in cohorts().values() for r in split] + confirm_selection()
    for name in ('val8', 'check8', 'bgtest8'):
        others.extend(reference(r, name) for r in ledger(name))
    if len(others) != 3867:
        raise ValueError('Unexpected wide26 split sizes')
    for name in ('train7nc', 'heldDev10', 'supplement10'):
        others.extend(reference(r, name) for r in ledger(name))
    for col, field in enumerate(('COCO ID', 'JPEG SHA-256', 'Flickr ID')):
        keys = {r[col] for r in rows}
        if len(keys) != len(rows) or not keys.isdisjoint(r[col] for r in others):
            raise ValueError(f'Duplicate or shared {field} in extra27')
    return rows


def build(root):
    rows = selection()
    by_id = {i: dict(id=i, file=str(root / 'extra27' / folder / f'{i:012d}.jpg'))
             for i, _, _, folder in rows}
    populate(root / 'train' / 'person.json', ANNOTATION_SHA, by_id)
    for i, digest, _, folder in rows:
        row = by_id[i]
        if 'gt' not in row or 'ignore' not in row:
            raise ValueError(f'Missing image metadata for {i}')
        if folder == 'bgtest9' and (row['gt'] or row['ignore']):
            raise ValueError(f'Unexpected person annotation in control {i}')
        if folder == 'check9' and not any(b['standing'] for b in row['gt']):
            raise ValueError(f'No standing person in check9 image {i}')
        row['sha256'] = digest
    result = list(by_id.values())
    portable = [{k: v for k, v in row.items() if k != 'file'} for row in result]
    if sha(json.dumps(portable, separators=(',', ':')).encode()) != PORTABLE_SHA:
        raise ValueError('Changed extra27 split or labels')
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--root', type=Path, required=True)
    parser.add_argument('--verify', action='store_true', help='verify every JPEG against its ledger hash')
    args = parser.parse_args()
    if not __debug__:
        parser.error('Run without -O to enable the original ledger checks')
    root = args.root.resolve()
    rows = build(root)
    if args.verify:
        for row in rows:
            verify_image(row)
    path = root / 'tail' / 'extra.json'
    path.parent.mkdir(parents=True, exist_ok=True)
    content = json.dumps(rows, separators=(',', ':')) + '\n'
    if not path.exists():
        path.write_text(content, encoding='utf-8')
    elif path.read_text(encoding='utf-8') != content:
        raise ValueError(f'Different manifest already exists at {path}')
    print('extra27', len(rows), 'images,', sum(len(r['gt']) for r in rows), 'people,',
          sum(not r['gt'] for r in rows), 'backgrounds')


if __name__ == '__main__':
    main()
