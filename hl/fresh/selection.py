"""Holdout selection, pinned to the tiny-vision v26.2 COCO conventions."""
from collections import defaultdict
import csv, hashlib, json
from pathlib import Path


def sha(x):
    return hashlib.sha256(x).hexdigest()


# Same criteria as corpus/split.py and corpus/pose11.py.

def valid(a):
    x, y, w, h = a['bbox']
    if not (h >= 75 and 0.19 <= w / h <= 0.7 and (0.245 <= a['area'] / w / h <= 0.95) and (not a['iscrowd']) and (a['num_keypoints'] >= 7)):
        return False
    p = a['keypoints']

    def mean(inds):
        q = [p[3 * i + 1] for i in inds if p[i * 3 + 2] > 0]
        return sum(q) / len(q) if len(q) else None
    s = mean((5, 6))
    l = mean((11, 12))
    m = mean((15, 16))
    return s is not None and l is not None and (m is not None) and (m - s > 0.52 * h) and (0.095 * h < l - s < 0.5 * h) and (m - l > 0.23 * h)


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



def select(annotation_path, repo):
    raw = annotation_path.read_bytes()
    if sha(raw) != '788e2dae83c86bd547be7fab269d6399df5671063d29a61360cdb2cc370d2b14':
        raise ValueError('Wrong COCO annotation digest')
    src = json.loads(raw)
    annotations = defaultdict(list)
    upright = set()
    for ann in src['annotations']:
        if ann['category_id'] != 1:
            continue
        i = ann['image_id']
        annotations[i].append(ann)
        if valid(ann) and any(len(p) >= 6 for p in ann['segmentation']):
            upright.add(i)
    ranked = sorted((x for x in src['images'] if x['id'] in upright),
                    key=lambda x: sha(('tiny-vision-v8-val-v1/'+str(x['id'])).encode()))
    main = [x for x in ranked if x['license'] in (4,5,7,8)]
    extra = [x for x in ranked if x['license'] in (1,2,3,6)]
    assert len(main) == 299 and len(extra) == 816
    with (repo/'corpus/val8.csv').open() as f:
        assert [x['id'] for x in main[:200]] == [int(r['image_id']) for r in csv.DictReader(f)]

    def pose(image):
        i = image['id']
        row = dict(id=i, height=image['height'], gt=[], ignore=[])
        for a in annotations[i]:
            h = a['bbox'][3]
            if a['iscrowd'] or h < 32:
                row['ignore'].append(a['bbox'])
            else:
                tag = int(h < 75) + 2 * (h >= .60 * image['height']) + 4 * seated(a['keypoints'], h) + 8 * valid(a)
                row['gt'].append(a['bbox'] + [tag])
        return row

    known = json.loads((repo/'results/pose11-boxes.json').read_text())['val8']
    assert known == [pose(x) for x in main[:200]], 'val8 label mismatch'
    selected = main[200:] + extra[:101]
    labels = [dict(pose(x), width=x['width']) for x in selected]
    assert len(set(x['id'] for x in labels)) == len(labels) == 200
    assert all(x['gt'] for x in labels)
    return selected, labels
