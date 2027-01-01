"""Restore and audit COCO val2017 holdout for v26.3, without running a detector."""
import argparse
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
import csv
import io
import json
from pathlib import Path
import sys

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent/'fresh'))
from selection import seated, select, sha, valid
from prepare import fetch, freeze, digest
from audit import SPLITS, check_local, history, read_csv, photo_id

ID_SHA = '486144ab1775f471c7d42837071f99e9cde887c39002d1545815ccc2b934bf8e'
SIZES = {'people': 30, 'background': 10}
PREFIX = 'tiny-vision-hl263-val2017-v1/'


def select_groups(annotations, repo, prior):
    # Validate the val2017 annotation file and all original val8 ground truth.
    select(annotations, repo)
    src = json.loads(annotations.read_bytes())
    people, pools = defaultdict(list), defaultdict(list)
    for ann in src['annotations']:
        if ann['category_id'] == 1:
            people[ann['image_id']].append(ann)
    for im in src['images']:
        i = im['id']
        if i in prior['image_ids'] or photo_id({'flickr': im['flickr_url']}) in prior['photos']:
            continue
        gt, ignore = [], []
        for ann in people[i]:
            h = ann['bbox'][3]
            if ann['iscrowd'] or h < 32:
                ignore.append(ann['bbox'])
            else:
                flags = (int(h < 75) + 2 * (h >= .6 * im['height']) +
                         4 * seated(ann['keypoints'], h) + 8 * valid(ann))
                gt.append(ann['bbox'] + [flags])
        row = dict(id=i, height=im['height'], gt=gt, ignore=ignore, width=im['width'])
        group = 'people' if gt else ('excluded' if ignore else 'background')
        pools[group].append((im, row, group))

    counts = {k: len(v) for k, v in pools.items()}
    if counts != dict(people=1143, background=2207, excluded=135):
        raise ValueError(f'Unexpected candidate pool sizes: {counts}')
    rows = []
    for group, n in SIZES.items():
        rows.extend(sorted(pools[group], key=lambda r: sha((PREFIX + str(r[0]['id'])).encode()))[:n])
    return rows, counts


def save_verified(out, name, raw):
    if (HERE/name).read_text().encode() != raw:
        raise ValueError(f'Generated {name} differs from frozen metadata')
    freeze(out/name, raw)


def restore(args, rows):
    ids = ''.join(f"{im['id']}\n" for im, _, _ in rows).encode()
    if sha(ids) != ID_SHA:
        raise ValueError('Holdout order differs from frozen image IDs')
    data = args.out/'data'
    data.mkdir(parents=True, exist_ok=True)
    save_verified(args.out, 'ids.txt', ids)
    labels = [row for _, row, _ in rows]
    packed = (json.dumps(labels, separators=(',', ':')) + '\n').encode()
    save_verified(args.out, 'labels.json', packed)
    expected = {int(r['image_id']): r['sha256'] for r in read_csv(HERE/'fresh.csv')}
    table = io.StringIO()
    writer = csv.writer(table, lineterminator='\n')
    writer.writerow(['image_id', 'sha256', 'n_instances', 'n_ignore', 'license_id',
                     'url', 'flickr', 'rgb_sha256', 'pixels_sha256', 'group'])
    with ThreadPoolExecutor(args.workers) as pool:
        hashes = pool.map(lambda r: fetch(r[0], data, expected), rows)
        for (im, row, group), (jpeg, rgb, pixels) in zip(rows, hashes, strict=True):
            writer.writerow([im['id'], jpeg, len(row['gt']), len(row['ignore']),
                             im['license'], im['coco_url'], im['flickr_url'], rgb, pixels, group])
    save_verified(args.out, 'fresh.csv', table.getvalue().encode())


def load_previous(args, prior):
    counts = []
    folders = (args.first, args.second, args.third, args.fourth, args.fifth, args.sixth, args.seventh)
    for j, folder in enumerate(folders, 1):
        name = 'fresh' if j == 1 else f'holdout{j}'
        manifest = folder/'fresh.csv'
        if manifest.read_text() != (HERE.parent/name/'fresh.csv').read_text():
            raise ValueError(f'Wrong earlier holdout: {name}')
        rows = read_csv(manifest)
        if len(rows) != (115 if j == 5 else 200):
            raise ValueError(f'Unexpected size for {name}')
        counts.append(len(rows))
        for row in rows:
            i = int(row['image_id'])
            path = folder/'data'/f'{i:012d}.jpg'
            jpeg, rgb, pixels = digest(path.read_bytes())
            if (jpeg, rgb, pixels) != (row['sha256'], row['rgb_sha256'], row['pixels_sha256']):
                raise ValueError(f'Previous holdout digest mismatch for {path}')
            prior['image_ids'].add(i)
            prior['photos'].add(photo_id(row))
            prior['jpeg'].add(jpeg)
            prior['rgb'].update((rgb, pixels))
    return counts


def check_fresh(directory, prior):
    rows = read_csv(directory/'fresh.csv')
    n = sum(SIZES.values())
    if len(rows) != n:
        raise ValueError('Unexpected holdout size')
    current = defaultdict(set)
    for row in rows:
        i = int(row['image_id'])
        path = directory/'data'/f'{i:012d}.jpg'
        jpeg, rgb, pixels = digest(path.read_bytes())
        if (jpeg, rgb, pixels) != (row['sha256'], row['rgb_sha256'], row['pixels_sha256']):
            raise ValueError(f'Unexpected holdout image: {path}')
        current['image_ids'].add(i)
        current['photos'].add(photo_id(row))
        current['jpeg'].add(jpeg)
        current['rgb'].update((rgb, pixels))
    for key, values in current.items():
        if len(values) != (2*n if key == 'rgb' else n):
            raise ValueError(f'Duplicate {key} within the holdout')
        if values & prior[key]:
            raise ValueError(f'Historical overlap in {key}')
    return current


def main(args):
    corpus = args.corpus or args.repo/'corpus'
    historical_jpegs, prior = history(corpus)
    historical_counts = {k: len(v) for k, v in prior.items()}
    previous = load_previous(args, prior)
    fixed = {int(r['image_id']) for s in ('val8', 'check8') for r in read_csv(corpus/(s+'.csv'))}
    training = {r['id'] for r in json.loads((args.trainset/'labels.json').read_text())}
    if len(fixed) != 500 or len(training) != 1800 or fixed & training:
        raise ValueError('Expected disjoint fixed 500 and training/development 1,800')
    prior['image_ids'].update(training | fixed)
    rows, counts = select_groups(args.first/'keypoints.json', args.repo, prior)
    restore(args, rows)
    holdout = check_fresh(args.out, prior)
    check_local(fixed, args.fixed, historical_jpegs, holdout)
    check_local(training, args.trainset/'data', historical_jpegs, holdout)
    groups = {}
    for key in SIZES:
        labels = [r for _, r, g in rows if g == key]
        groups[key] = dict(images=len(labels), people=sum(len(r['gt']) for r in labels),
                           ignore=sum(len(r['ignore']) for r in labels))
    report = dict(holdout=len(rows), groups=groups, candidate_counts=counts,
                  historical_csv_count=len(SPLITS), historical_distinct_values=historical_counts,
                  local_images_decoded=dict(previous_holdouts=previous, fixed=len(fixed),
                                            training_and_development=len(training)),
                  matches_to_holdout=0)
    output = json.dumps(report, indent=2) + '\n'
    freeze(args.out/'audit.json', output.encode())
    print(output, end='')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--repo', type=Path, default=HERE.parents[1])
    parser.add_argument('--corpus', type=Path)
    for key in ('first', 'second', 'third', 'fourth', 'fifth', 'sixth', 'seventh', 'fixed', 'trainset', 'out'):
        parser.add_argument('--'+key, type=Path, required=True)
    parser.add_argument('-j', '--workers', type=int, default=10)
    main(parser.parse_args())
