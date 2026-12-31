"""Select only the required JPEGs from COCO 2017 or verify a prepared tree."""
import argparse
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from lists import ANNOTATION_SHA, cohorts, ledger, reference, sha
from confirm import selection


def inputs():
    rows = [r for split in cohorts().values() for r in split]
    rows += selection()
    for split in ('val8', 'check8', 'bgtest8'):
        rows.extend(reference(r, split) for r in ledger(split))
    if len(rows) != 3867:
        raise ValueError('Unexpected number of photographs')
    for i, name in enumerate(('COCO ID', 'JPEG hash', 'Flickr ID')):
        if len({r[i] for r in rows}) != len(rows):
            raise ValueError('Duplicate ' + name)
    yield 'annotations/person_keypoints_train2017.json', 'train/person.json', ANNOTATION_SHA
    for i, digest, _, folder in rows:
        source = 'val2017' if folder == 'val8' else 'train2017'
        yield f'{source}/{i:012d}.jpg', f'{folder}/{i:012d}.jpg', digest


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--root', type=Path, required=True)
    parser.add_argument('--coco', type=Path, help='copy missing files from an extracted COCO 2017 dataset')
    parser.add_argument('--list', action='store_true', help='print relative source, destination and SHA-256 only')
    args = parser.parse_args()
    if not __debug__:
        parser.error('Run without -O')
    todo = list(inputs())
    if args.list:
        for job in todo:
            print(*job, sep='\t')
        return

    def check(job):
        source, dest, expected = job
        path = args.root / dest
        if path.exists():
            if sha(path.read_bytes()) != expected:
                raise ValueError(f'Existing file has wrong SHA-256: {path}')
        elif args.coco:
            data = (args.coco / source).read_bytes()
            if sha(data) != expected:
                raise ValueError(f'Wrong SHA-256: {source}')
            path.parent.mkdir(exist_ok=True, parents=True)
            with path.open('xb') as f:
                f.write(data)
        else:
            raise FileNotFoundError(path)

    with ThreadPoolExecutor(max_workers=4) as workers:
        list(workers.map(check, todo))
    print('Verified annotations and 3867 JPEGs, disjoint by ID, JPEG hash and Flickr ID')


if __name__ == '__main__':
    main()
