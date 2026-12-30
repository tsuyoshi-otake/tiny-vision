"""Prepare a one-time holdout using COCO train2017 metadata, independent of image scores.

Run after split.py and download.py. Reads the existing manifest without changing
it. Skip the first 1,240 ranked photos (the 1,224-strong prior sample plus
16 prefetched candidates), then sort by SHA256 of a constant prefix and COCO ID.
Only pass the resulting final.json to the evaluator once training is frozen.
"""
import csv
import hashlib
import json
import statistics
import argparse
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from PIL import Image
from split import ROOT
from order import order
from download import fetch

def key(row):
    return hashlib.sha256(f"tiny-vision-final-v1/{row['id']}".encode()).digest()

def main():
    args = argparse.ArgumentParser()
    args.add_argument('--workers', type=int, default=12)
    opts = args.parse_args()
    with Path(__file__).with_name('manifest.csv').open() as stream:
        prior = {int(r['image_id']): r['sha256'] for r in csv.DictReader(stream)}
    if len(prior) != 1224:
        raise ValueError("Unexpected reference subset size")
    ordered = order()
    if {r['id'] for r in ordered[:1224]} != set(prior):
        raise ValueError("Unexpected reference subset membership")
    selected = sorted(ordered[1240:], key=key)[:150]
    if len(selected) != 150 or len({r['id'] for r in selected} | set(prior)) != 1374:
        raise ValueError("Unexpected held-out sample size or overlap")
    target = ROOT/'final'
    target.mkdir(exist_ok=True)
    for row in selected:
        row['file'] = str(target/(row['name']+'.jpg'))
    with ThreadPoolExecutor(opts.workers) as executor:
        records = list(executor.map(fetch,selected))
    if any(r is None for r in records):
        raise OSError('Incomplete batch. Retry with the same command.')
    if len({r['sha256'] for r in records} | set(prior.values())) != 1374:
        raise ValueError('Identical file(s) detected in the held-out or reference data')
    gt = [g for r in records for g in r['gt']]
    if len({g['id'] for g in gt}) != len(gt):
        raise ValueError('Duplicate instance ID')
    fields = ['image_id','sha256','n_instances','n_ignore','license_id','url','flickr']
    lines = [fields]
    for row in records:
        with Image.open(row['file']) as im:
            im.load()
            if im.size != (row['width'],row['height']):
                raise ValueError(row['id'])
        lines.append(list(map(str,[row['id'],row['sha256'],len(row['gt']),
            len(row['ignore']),row['license'],row['url'],row['flickr']])))
    ledger = Path(__file__).with_name('extra.csv')
    if ledger.exists():
        with ledger.open() as f:
            if list(csv.reader(f)) != lines:
                raise ValueError('Held-out metadata changed')
    else:
        with ledger.open('x',newline='') as f:
            csv.writer(f,lineterminator='\n').writerows(lines)
    out = ROOT/'stage-final.json'
    out.write_text(json.dumps(records,separators=(',',':')))
    out.replace(ROOT/'final.json')
    print('images, selected, excluded',len(records),len(gt),sum(len(r['ignore']) for r in records))
    print('median height',statistics.median(g['h'] for g in gt))
    print('licenses',Counter(r['license'] for r in records))
    print('ledger SHA256',hashlib.sha256(ledger.read_bytes()).hexdigest())

if __name__ == '__main__':
    main()
