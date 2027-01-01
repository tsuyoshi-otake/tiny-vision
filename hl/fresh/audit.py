"""Compare the frozen val2017 holdout with historical and local data."""
import argparse
from collections import defaultdict
import csv
import json
from pathlib import Path

from prepare import digest, sha, HERE

SPLITS = """
bgdev6 bgtest10 bgtest6 bgtest7 bgtest8 bgtest9 check10 check3 check4 check5 check6
check7 check8 check9 dev4 dev5 empty5 excluded-bgtest10 excluded-check10
excluded-heldDev10 excluded-supplement10 excluded7 excluded7nc excluded8 excluded8nc
excluded9 excluded_rgb7nc extra heldDev10 manifest neg6 poses10 prefetched9 supplement10
train15 train5 train6 train7nc train8nc val8
""".split()
INDEX_SHA = 'e1e24924dda5c0bce437df258c4a7af0d3a960d7b3ceaa4678ec85d037ce9406'


def read_csv(p):
    with p.open() as f:
        return list(csv.DictReader(f))


def history(corpus):
    index = []
    by_id = {}
    ids, flickr, jpegs, rgb = set(), set(), set(), set()
    for path in sorted(corpus/(name + '.csv') for name in SPLITS):
        index.append(path.name + ':' + sha(path.read_text().encode()) + '\n')
        for row in read_csv(path):
            for k in ('image_id', 'matched_id', 'replacement_id', 'excluded_id'):
                if row.get(k):
                    ids.add(int(row[k]))
            for k in ('sha256', 'jpeg_sha256'):
                if row.get(k):
                    jpegs.add(row[k])
            for k in ('pixel_sha256', 'rgb_sha256', 'rgb', 'rgb_sha256_no_size'):
                if row.get(k):
                    rgb.add(row[k])
            if row.get('flickr_id'):
                flickr.add(int(row['flickr_id']))
            if row.get('flickr'):
                flickr.add(photo_id(row))
            if row.get('image_id') and row.get('sha256'):
                by_id[int(row['image_id'])] = row['sha256']
    if sha(''.join(index).encode()) != INDEX_SHA:
        raise ValueError('Historical ledgers differ from tiny-vision cbef269')
    return by_id, dict(image_ids=ids, photos=flickr, jpeg=jpegs, rgb=rgb)


def photo_id(row):
    return int(row['flickr'].rsplit('/', 1)[1].split('_')[0])


def check_fresh(directory, prior):
    rows = read_csv(directory/'fresh.csv')
    data = defaultdict(set)
    for row in rows:
        i = int(row['image_id'])
        path = directory/'data'/f'{i:012d}.jpg'
        jpeg, rgb, pixels = digest(path.read_bytes())
        if (jpeg, rgb, pixels) != (row['sha256'], row['rgb_sha256'], row['pixels_sha256']):
            raise ValueError(f'Holdout digest mismatch for {path}')
        data['image_ids'].add(i)
        data['photos'].add(photo_id(row))
        data['jpeg'].add(jpeg)
        data['rgb'].update((rgb, pixels))
    if len(rows) != 200:
        raise ValueError('Unexpected holdout size')
    for k, values in data.items():
        if len(values) != (400 if k == 'rgb' else 200):
            raise ValueError(f'Duplicate in holdout {k}')
        if values & prior[k]:
            raise ValueError(f'Historical overlap in {k}: {values & prior[k]}')
    return data


def check_local(ids, folder, historical_jpegs, holdout):
    for i in ids:
        path = folder/f'{i:012d}.jpg'
        jpeg, rgb, pixels = digest(path.read_bytes())
        if historical_jpegs[i] != jpeg:
            raise ValueError(f'Historical digest mismatch for {path}')
        if i in holdout['image_ids'] or jpeg in holdout['jpeg'] or {rgb, pixels} & holdout['rgb']:
            raise ValueError(f'Holdout overlaps with {path}')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--corpus', type=Path, default=HERE.parent/'repo/corpus')
    parser.add_argument('--out', type=Path, default=HERE)
    parser.add_argument('--fixed', type=Path, default=HERE.parent/'data')
    parser.add_argument('--trainset', type=Path, default=HERE.parent/'trainset')
    args = parser.parse_args()
    historical_jpegs, prior = history(args.corpus)
    holdout = check_fresh(args.out, prior)
    fixed = {int(r['image_id']) for s in ['val8','check8']
             for r in read_csv(args.corpus/(s+'.csv'))}
    training = {r['id'] for r in json.loads((args.trainset/'labels.json').read_text())}
    if len(fixed) != 500 or len(training) != 1800 or fixed & training:
        raise ValueError('Expected a disjoint 500 / 1,800 split')
    check_local(fixed, args.fixed, historical_jpegs, holdout)
    check_local(training, args.trainset/'data', historical_jpegs, holdout)
    result = dict(holdout=200, historical_csv_count=len(SPLITS),
                  historical_distinct_values={k: len(v) for k,v in prior.items()},
                  local_images_decoded=dict(fixed=len(fixed), training_and_development=len(training)),
                  matches_to_holdout=0)
    print(json.dumps(result, indent=2))


if __name__ == '__main__':
    main()
