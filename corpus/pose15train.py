"""Restore the 1,120 COCO train2017 images in train15.csv and more.json.

Set PEOPLE_ROOT to the directory containing the original person.json.
The default fetches only missing JPEGs. See TRAIN15.md for source credits.
"""
import argparse
import csv
import json
import mmap
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from check8 import ANNOTATION_SHA, HERE, acquire, flickr, sha
from pose11 import populate
from split import ROOT, items

MANIFEST_SHA = 'da83d07fb9a64260c4b555408d75e610c0f78328262130b25839647b087d8668'
PORTABLE_SHA = 'cbdbc38e505cbab9160fc8e7571f0e1c72b90edae2e76761729604aa0e4afc98'
PRIOR = ('manifest extra dev4 dev5 bgdev6 check3 check4 check5 check6 check7 check8 check9 '
         'check10 val8 bgtest6 bgtest7 bgtest8 bgtest9 bgtest10 empty5 supplement10 heldDev10 '
         'poses10 train5 train6 train7nc train8nc neg6')


def subset():
    path = Path(__file__).with_name('train15.csv')
    assert sha(path.read_bytes()) == MANIFEST_SHA, path
    with path.open(newline='') as f:
        rows = list(csv.DictReader(f))
    refs = {int(r['image_id']): r for r in rows}
    hashes = {r['sha256'] for r in rows}
    photos = {flickr(r['flickr']) for r in rows}
    pixels = {r['rgb'] for r in rows}
    assert len(rows) == len(refs) == len(hashes) == len(photos) == len(pixels) == 1120
    assert Counter(r['source_group'] for r in rows) == dict(
        wrists=38, seated=230, crowd=400, occluded=177, edge=200, wide=75)
    for name in PRIOR.split():
        with (HERE / (name + '.csv')).open(newline='') as f:
            for r in csv.DictReader(f):
                photo = flickr(r['flickr']) if 'flickr' in r else int(r['flickr_id'])
                assert int(r['image_id']) not in refs and r['sha256'] not in hashes and photo not in photos, name
    return refs


def annotations(refs, folder):
    path = ROOT / 'person.json'
    entries = {i: dict(id=i, file=str(folder / f'{i:012d}.jpg')) for i in refs}
    # populate verifies the train2017 digest, then reconstructs the pose11 fields.
    populate(path, ANNOTATION_SHA, entries)
    with path.open('rb') as fp, mmap.mmap(fp.fileno(), 0, access=mmap.ACCESS_READ) as data:
        start = data.find(b'"images":')
        end = data.rfind(b']', start, data.find(b'"annotations":'))
        images = {r['id']: r for r in items(data, start, end, b'{"license":') if r['id'] in refs}
    for i, ref in refs.items():
        image = images[i]
        filename = f'{i:012d}.jpg'
        assert image['file_name'] == filename, i
        assert image['license'] == int(ref['license_id']) == 4, i
        assert image['coco_url'] == ref['url'] == 'http://images.cocodataset.org/train2017/' + filename, i
        assert image['flickr_url'] == ref['flickr'], i
        gt = entries[i]['gt']
        assert not any(b['standing'] for b in gt) and any(any(b['keypoints'][2::3]) for b in gt), i
    rows = list(entries.values())
    portable = [{k: v for k, v in row.items() if k != 'file'} for row in rows]
    assert sha(json.dumps(portable, separators=(',', ':')).encode()) == PORTABLE_SHA
    return rows


def restore(entry, ref, verify):
    # acquire checks the format and dimensions. Move a download into place
    # only after the compressed file and the decoded pixels both match.
    item = dict(entry, url=ref['url'].replace('http://', 'https://', 1))
    jpeg, rgb, source = acquire(item, verify)
    assert (jpeg, rgb) == (ref['sha256'], ref['rgb']), entry['id']
    if source != Path(entry['file']):
        source.replace(entry['file'])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument('--verify', action='store_true', help='verify existing JPEGs and JSON offline')
    mode.add_argument('--annotations-only', action='store_true', help='rebuild JSON without JPEGs or network')
    parser.add_argument('--workers', type=int, default=6)
    args = parser.parse_args()
    if not __debug__ or args.workers < 1:
        parser.error('Run without -O and use at least one worker')
    refs = subset()
    folder = (ROOT / 'new').resolve()
    rows = annotations(refs, folder)
    output = ROOT / 'more.json'
    content = json.dumps(rows, separators=(',', ':')) + '\n'
    if args.verify or output.exists():
        assert output.read_text() == content, output
    if not args.annotations_only:
        if not args.verify:
            folder.mkdir(exist_ok=True)
        with ThreadPoolExecutor(args.workers) as pool:
            list(pool.map(lambda r: restore(r, refs[r['id']], args.verify), rows))
    if not args.verify and not output.exists():
        output.write_text(content)
    print(output, len(rows), 'images,', sum(len(r['gt']) for r in rows), 'people')


if __name__ == '__main__':
    main()
