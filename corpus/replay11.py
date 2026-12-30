"""Restore only the two frozen train2017 evaluation slices, in ledger order.

Run from the repository root after downloading person.json to PEOPLE_ROOT.
This does not resample or reaudit the original train/dev/test separation.
For the COCO val2017 comparison use corpus/val8.py, then eval/check.py.
"""
import argparse
import csv
import json
import mmap
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from check8 import ANNOTATION_SHA, HERE, SLICES, acquire, ledger_row, sha
from split import ROOT, items, valid


def annotations(ids):
    with (ROOT / 'person.json').open('rb') as fp, mmap.mmap(fp.fileno(), 0, access=mmap.ACCESS_READ) as data:
        if sha(data) != ANNOTATION_SHA:
            raise ValueError('Unexpected COCO train2017 keypoints digest')
        mark = data.find(b'"annotations":')
        start = data.find(b'"images":')
        records = {}
        for r in items(data, start, data.rfind(b']', start, mark), b'{"license":'):
            i = r['id']
            if i in ids:
                records[i] = dict(name=Path(r['file_name']).stem, id=i,
                                  width=r['width'], height=r['height'], license=r['license'],
                                  flickr=r['flickr_url'], url=r['coco_url'], gt=[], ignore=[])
        start = data.find(b'{"segmentation":', mark)
        end = data.rfind(b']', start, data.find(b'"categories":', start))
        for ann in items(data, start, end, b'{"segmentation":'):
            record = records.get(ann['image_id'])
            if record is None:
                continue
            box = dict(zip(('x', 'y', 'w', 'h'), ann['bbox']))
            if valid(ann):
                polygons = [list(zip(p[::2], p[1::2])) for p in ann['segmentation'] if len(p) >= 6]
                if polygons:
                    box.update(id=ann['id'], poly=max(polygons, key=len), polys=polygons,
                               keypoints=ann['keypoints'], area=ann['area'])
                    record['gt'].append(box)
                    continue
            record['ignore'].append(box)
    return records


def restore(pair):
    row, expected = pair
    _, _, source = acquire(row, False)
    if list(map(str, ledger_row(row))) != expected:
        raise ValueError(f'Image or annotation mismatch for {row["id"]}')
    if source != Path(row['file']):
        source.replace(row['file'])
    return row


def ledger(name):
    with (HERE / (name + '.csv')).open() as f:
        return list(csv.reader(f))[1:]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--dev', action='store_true', help='Restore only the calibration split')
    args = parser.parse_args()
    splits = {}
    for label, count in SLICES:
        rows = ledger(label)
        if len(rows) != count:
            raise ValueError(f'Unexpected size of {label}')
        splits[label] = rows
    ids = {int(row[0]) for rows in splits.values() for row in rows}
    if len(ids) != sum(len(rows) for rows in splits.values()):
        raise ValueError('Duplicate image IDs')
    if args.dev:
        # Twelve controls could not be retrieved for calibration.
        dev = ledger('manifest')[1::25] + ledger('dev4') + ledger('dev5') + [r for r in ledger('bgdev6')[:169] if r[0] != "443006"]
        excluded = sum(splits.values(), []) + ledger('val8')
        for col in (0, 1):  # COCO id and JPEG SHA-256
            keys = {r[col] for r in dev}
            if len(keys) != 617 or keys.intersection(r[col] for r in excluded):
                raise ValueError('Duplicate development or test data')
        ids = {int(r[0]) for r in dev}
        splits = {'dev11': dev}
    records = annotations(ids)
    with ThreadPoolExecutor(8) as pool:
        for label, rows in splits.items():
            folder = ROOT / label
            folder.mkdir(exist_ok=True)
            inputs = []
            for entry in rows:
                record = records[int(entry[0])]
                record['file'] = str(folder / (record['name'] + '.jpg'))
                inputs.append((record, entry))
            restored = list(pool.map(restore, inputs))
            target = ROOT / (label + '.json')
            content = json.dumps(restored, separators=(',', ':'))
            if target.exists() and target.read_text() != content:
                raise ValueError(f'{target} already exists with different content')
            if not target.exists():
                target.write_text(content)
            print(label, len(restored), 'images,', sum(len(r['gt']) for r in restored), 'people')


if __name__ == '__main__':
    main()
