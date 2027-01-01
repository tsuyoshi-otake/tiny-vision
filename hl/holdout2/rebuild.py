"""Restore and audit the second independent 200-photo COCO val2017 set."""
import argparse
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
import csv
import io
import json
from pathlib import Path
import sys

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / 'fresh'))
from selection import seated, select, sha, valid
from prepare import fetch, freeze
from audit import SPLITS, check_fresh, check_local, history, read_csv

ID_SHA = 'ad4ec7d9f195419c194121da7fc216a0e6439b4806c84ddba62374be61b9a47f'


def select_second(annotation_file, repo):
    # select() checks the exact keypoints file, the val8 ordering, and all
    # 200 original evaluation labels. Its last 101 items are the first
    # 101 entries from the alternative-license group.
    first, _ = select(annotation_file, repo)
    src = json.loads(annotation_file.read_bytes())
    people = defaultdict(list)
    eligible = set()
    for ann in src['annotations']:
        if ann['category_id'] != 1:
            continue
        people[ann['image_id']].append(ann)
        if valid(ann) and any(len(p) >= 6 for p in ann['segmentation']):
            eligible.add(ann['image_id'])
    pool = sorted((im for im in src['images']
                   if im['id'] in eligible and im['license'] in (1, 2, 3, 6)),
                  key=lambda im: sha(('tiny-vision-v8-val-v1/' + str(im['id'])).encode()))
    if len(pool) != 816 or first[99:] != pool[:101]:
        raise ValueError('Unexpected candidate order or overlap with first holdout')

    def label(im):
        gt, ignore = [], []
        for ann in people[im['id']]:
            h = ann['bbox'][3]
            if ann['iscrowd'] or h < 32:
                ignore.append(ann['bbox'])
            else:
                flags = (int(h < 75) + 2 * (h >= .6 * im['height']) +
                         4 * seated(ann['keypoints'], h) + 8 * valid(ann))
                gt.append(ann['bbox'] + [flags])
        if not gt:
            raise ValueError(f"Missing ground truth for {im['id']}")
        return dict(id=im['id'], height=im['height'], gt=gt,
                    ignore=ignore, width=im['width'])

    images = pool[101:301]
    return images, [label(im) for im in images]


def save_verified(out, name, raw):
    if (HERE/name).read_text().encode() != raw:
        raise ValueError(f'Generated {name} differs from frozen metadata')
    freeze(out/name, raw)


def restore(args):
    images, labels = select_second(args.previous/'keypoints.json', args.repo)
    ids = ''.join(f"{im['id']}\n" for im in images).encode()
    if sha(ids) != ID_SHA:
        raise ValueError('Second holdout differs from frozen image IDs')
    data = args.out/'data'
    data.mkdir(parents=True, exist_ok=True)
    save_verified(args.out, 'ids.txt', ids)
    packed = (json.dumps(labels, separators=(',', ':')) + '\n').encode()
    save_verified(args.out, 'labels.json', packed)
    expected = {int(r['image_id']): r['sha256'] for r in read_csv(HERE/'fresh.csv')}
    table = io.StringIO()
    writer = csv.writer(table, lineterminator='\n')
    writer.writerow(['image_id', 'sha256', 'n_instances', 'n_ignore', 'license_id',
                     'url', 'flickr', 'rgb_sha256', 'pixels_sha256'])
    with ThreadPoolExecutor(args.workers) as pool:
        hashes = pool.map(lambda x: fetch(x, data, expected), images)
        for im, row, (jpeg, rgb, pixels) in zip(images, labels, hashes, strict=True):
            writer.writerow([im['id'], jpeg, len(row['gt']), len(row['ignore']),
                             im['license'], im['coco_url'], im['flickr_url'], rgb, pixels])
    manifest = table.getvalue().encode()
    save_verified(args.out, 'fresh.csv', manifest)


def audit(args):
    corpus = args.corpus or args.repo/'corpus'
    historical_jpegs, prior = history(corpus)
    historical_counts = {k: len(v) for k, v in prior.items()}
    previous = check_fresh(args.previous, prior)
    if (args.previous/'fresh.csv').read_text() != (HERE.parent/'fresh/fresh.csv').read_text():
        raise ValueError('Wrong previous holdout')
    for key, values in previous.items():
        prior[key].update(values)
    holdout = check_fresh(args.out, prior)
    fixed = {int(r['image_id']) for s in ('val8', 'check8') for r in read_csv(corpus/(s+'.csv'))}
    training = {r['id'] for r in json.loads((args.trainset/'labels.json').read_text())}
    if len(fixed) != 500 or len(training) != 1800 or fixed & training:
        raise ValueError('Expected disjoint fixed 500 and training/development 1,800')
    check_local(fixed, args.fixed, historical_jpegs, holdout)
    check_local(training, args.trainset/'data', historical_jpegs, holdout)
    report = dict(holdout=200, historical_csv_count=len(SPLITS),
                  historical_distinct_values=historical_counts,
                  local_images_decoded=dict(first_holdout=200, fixed=len(fixed),
                                            training_and_development=len(training)),
                  matches_to_holdout=0)
    output = json.dumps(report, indent=2) + '\n'
    save_verified(args.out, 'audit.json', output.encode())
    print(output, end='')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--repo', type=Path, default=HERE.parents[1])
    parser.add_argument('--corpus', type=Path)
    parser.add_argument('--previous', type=Path, required=True)
    parser.add_argument('--fixed', type=Path, required=True)
    parser.add_argument('--trainset', type=Path, required=True)
    parser.add_argument('--out', type=Path, required=True)
    parser.add_argument('-j', '--workers', type=int, default=10)
    args = parser.parse_args()
    restore(args)
    audit(args)
