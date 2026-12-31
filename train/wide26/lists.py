"""Build the v26 training, calibration and development manifests without network access.

Run python -B train/wide26/lists.py --root data [--verify] from the repo root.
Place COCO person_keypoints_train2017.json at data/train/person.json.
Keep 12-digit JPEG names in data/train/images, data/neg6 and data/dev11.
"""
import argparse
from concurrent.futures import ThreadPoolExecutor
import json
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / 'corpus'))
import pose14train
import pose15train
from check8 import ANNOTATION_SHA, flickr, sha
from pose11 import populate
from replay11 import ledger

# Hash the full content (including JPEG digests) except machine-specific paths.
PORTABLE_SHA = {
    'fit': '08dd9638c41db745e563d6a8f7717ef106b3b740b751d12b7c169b5fa710f63a',
    'cal': 'dea1eb7b986947515251b3d2a34fdddd12162258fb2bf4d0b92fe461db25c87d',
    'dev': '4dee528e16acf6d982e1cd4108b2c762419bba8abd721f112a6b33ff7099371e',
}


def reference(row, folder):
    return (int(row[0]), row[1], flickr(row[6]), folder)


def cohorts():
    # Use the original audits including JPEG hashes, Flickr IDs and held-out sets.
    train = [reference(r, 'train/images') for r in pose14train.subset()]
    train += [(i, r['sha256'], flickr(r['flickr']), 'train/images')
              for i, r in pose15train.subset().items()]
    neg = [reference(r, 'neg6') for r in ledger('neg6') if r[4] == '4'][:250]
    # Exactly the 617 development photos restored by corpus/replay11.py --dev.
    dev = ledger('manifest')[1::25] + ledger('dev4') + ledger('dev5')
    dev += [r for r in ledger('bgdev6')[:169] if r[0] != '443006']
    splits = {'fit': train[::2], 'cal': train[1::2] + neg,
              'dev': [reference(r, 'dev11') for r in dev]}
    assert [len(r) for r in splits.values()] == [1117, 1366, 617]
    all_rows = [r for rows in splits.values() for r in rows]
    reserved = [reference(r, name) for name in ('val8', 'check8', 'bgtest8', 'heldDev10')
                for r in ledger(name)]
    for col, field in enumerate(('COCO ID', 'JPEG SHA-256', 'Flickr ID')):
        keys = {r[col] for r in all_rows}
        if len(keys) != len(all_rows) or not keys.isdisjoint(r[col] for r in reserved):
            raise ValueError(f'Duplicate or reserved {field} in wide26 inputs')
    return splits


def build(root):
    splits = cohorts()
    by_id = {i: dict(id=i, file=str(root / folder / f'{i:012d}.jpg'))
             for rows in splits.values() for i, _, _, folder in rows}
    populate(root / 'train' / 'person.json', ANNOTATION_SHA, by_id)
    result = {}
    for name, rows in splits.items():
        result[name] = []
        for i, digest, _, folder in rows:
            row = by_id[i]
            if 'width' not in row or 'height' not in row:
                raise ValueError(f'Missing image metadata for {i}')
            if folder == 'neg6' and (row['gt'] or row['ignore']):
                raise ValueError(f'Unexpected person in neg6 image {i}')
            row['sha256'] = digest
            result[name].append(row)
        portable = [{k: v for k, v in r.items() if k != 'file'} for r in result[name]]
        if sha(json.dumps(portable, separators=(',', ':')).encode()) != PORTABLE_SHA[name]:
            raise ValueError(f'Different image list or annotations in {name}')
    assert sum(len(r['gt']) for r in result['dev']) == 1819
    assert not any(r['gt'] for r in result['dev'][449:])
    assert sum(len(r['gt']) for s in ('fit', 'cal') for r in result[s]) == 9743
    return result


def verify_image(row):
    path = Path(row['file'])
    if sha(path.read_bytes()) != row['sha256']:
        raise ValueError(f'JPEG hash mismatch for {path}')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--root', type=Path, required=True)
    parser.add_argument('--verify', action='store_true', help='also verify all JPEGs against the ledgers')
    args = parser.parse_args()
    if not __debug__:
        parser.error('Run without -O to enable the original ledger checks')
    root = args.root.resolve()
    splits = build(root)
    if args.verify:
        with ThreadPoolExecutor(max_workers=4) as pool:
            list(pool.map(verify_image, (row for rows in splits.values() for row in rows)))
    for name, rows in splits.items():
        path = root / (name + '.json')
        content = json.dumps(rows, separators=(',', ':')) + '\n'
        if path.exists():
            if path.read_text(encoding='utf-8') != content:
                raise ValueError(f'Different manifest already exists at {path}')
        else:
            path.write_text(content, encoding='utf-8')
        print(name, len(rows), 'images,', sum(len(r['gt']) for r in rows), 'people,',
              sum(not r['gt'] for r in rows), 'backgrounds')


if __name__ == '__main__':
    main()
