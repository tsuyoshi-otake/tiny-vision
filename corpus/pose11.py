"""Tag all non-crowd COCO persons >=32 pixels in the fixed v11 image lists.

Run after replay11.py, replay11.py --dev and val8.py. This is a distinct
evaluation from the original upright-only task. Near and small describe
apparent size. 'seated' is a heuristic based on labelled joint positions.
"""
import argparse
import json
import mmap
from pathlib import Path

from check8 import ANNOTATION_SHA, sha
from split import ROOT, items, valid

VAL_SHA = '788e2dae83c86bd547be7fab269d6399df5671063d29a61360cdb2cc370d2b14'
COUNTS = {'dev11': 617, 'val8': 200, 'check8': 300, 'bgtest8': 150}


def seated(points, h):
    """COCO indices start at zero. Both visible and occluded labels count.

    Keep an upright torso and a bent leg, with the knee close to the hip
    in height and the ankle well below it. Exclude an extended opposite
    thigh to reduce walking poses. Riding and crouching may still qualify.
    """
    def joint(i):
        x, y, visibility = points[3*i:3*i+3]
        return (x, y) if visibility else None

    shoulders = [p for p in (joint(5), joint(6)) if p]
    if not shoulders:
        return False
    sx, sy = (sum(v) / len(shoulders) for v in zip(*shoulders))
    for i in (11, 12):
        hip, knee, ankle = joint(i), joint(i+2), joint(i+4)
        if not (hip and knee and ankle):
            continue
        if hip[1]-sy < .20*h or abs(hip[0]-sx) > .28*h:
            continue
        if abs(knee[1]-hip[1]) > .12*h or ankle[1]-knee[1] < .14*h:
            continue
        other = 23-i  # 11 and 12 are the two hips.
        a, b = joint(other), joint(other+2)
        if a and b and b[1]-a[1] > .18*h:
            continue
        return True
    return False


def populate(path, digest, selected):
    with path.open('rb') as fp, mmap.mmap(fp.fileno(), 0, access=mmap.ACCESS_READ) as data:
        if sha(data) != digest:
            raise ValueError(f'Unexpected annotation digest for {path}')
        mark = data.find(b'"annotations":')
        start = data.find(b'"images":')
        for image in items(data, start, data.rfind(b']', start, mark), b'{"license":'):
            row = selected.get(image['id'])
            if row is not None:
                row.update(width=image['width'], height=image['height'], gt=[], ignore=[])
        start = data.find(b'{"segmentation":', mark)
        end = data.rfind(b']', start, data.find(b'"categories":', start))
        for ann in items(data, start, end, b'{"segmentation":'):
            row = selected.get(ann['image_id'])
            if row is None or ann['category_id'] != 1:
                continue
            box = dict(zip('xywh', ann['bbox']))
            h = box['h']
            if ann['iscrowd'] or h < 32:
                row['ignore'].append(box)
                continue
            points = ann['keypoints']
            if len(points) != 51:
                raise ValueError(f'Unexpected COCO keypoints in annotation {ann["id"]}')
            box.update(small=h < 75, near=h >= .60*row['height'], seated=seated(points, h),
                       standing=valid(ann), keypoints=points)
            row['gt'].append(box)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--out', type=Path, default=ROOT/'pose11')
    parser.add_argument('--split', nargs='+', choices=COUNTS, default=list(COUNTS))
    args = parser.parse_args()
    if args.out.resolve() == ROOT.resolve():
        parser.error('Choose a separate output directory to preserve the source lists')
    args.out.mkdir(exist_ok=True, parents=True)
    splits = {}
    for name in args.split:
        rows = json.loads((ROOT/(name+'.json')).read_text())
        if name == 'dev11':
            # Accept the original list or the 617 images restored by replay11.py.
            if len(rows) == 629:
                rows = [r for r in rows[:618] if r['id'] != 443006]
        if len(rows) != COUNTS[name]:
            raise ValueError(f'Unexpected image count in {name}')
        splits[name] = [dict(id=r['id'], file=r['file']) for r in rows]
    for val, path, digest in [(False, ROOT/'person.json', ANNOTATION_SHA),
                              (True, ROOT/'val8'/'annotations.json', VAL_SHA)]:
        rows = [r for name, batch in splits.items() if (name == 'val8') == val for r in batch]
        selected = {r['id']: r for r in rows}
        if len(selected) != len(rows):
            raise ValueError('Duplicate image IDs')
        if selected:
            populate(path, digest, selected)
    for name, rows in splits.items():
        truth = [b for r in rows for b in r['gt']]
        tags = {key: sum(b[key] for b in truth) for key in ('small', 'near', 'seated', 'standing')}
        controls = rows[449:] if name == 'dev11' else rows if name == 'bgtest8' else []
        if any(r['gt'] for r in controls):
            raise ValueError('Unexpected person in background split')
        print(name, len(rows), 'images', len(truth), 'targets', tags, flush=True)
        (args.out/(name+'.json')).write_text(json.dumps(rows, separators=(',', ':')))


if __name__ == '__main__':
    main()
