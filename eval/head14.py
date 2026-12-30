"""Person detection by head visibility on COCO, using corpus/pose11.py labels.

Example: python eval/head14.py --pose-dir /tmp/pose11 results/v13-{val8,check8}.json

This measures person boxes at IoU >= .50, not head localization. One visible
ear qualifies. Unlabelled points do not establish occlusion or a missing head.
Top-edge contact and nearby wrists are proxies for cropping and proximity.
Groups can overlap. Only 'all' has attributable false positives and precision.
"""
import argparse
import csv
import io
import json
import math
from collections import Counter
from pathlib import Path

from groups11 import close_wrists, geometry
from pose11 import match, percent
from report11 import verify

HEAD = ('head_unknown', 'head_hidden', 'head_visible')
PEOPLE = ('all', *reversed(HEAD), 'nose_visible', 'eye_visible', 'ear_visible',
          'top_edge', 'edge', 'overlap', 'occluded', 'small', 'near', 'seated',
          'standing', 'head_visible_small', 'head_visible_overlap')
PAIR_VISIBILITY = ('adjacent_none_visible', 'adjacent_one_visible', 'adjacent_visible')
PAIRS = ('adjacent', *reversed(PAIR_VISIBILITY), 'wrists', 'wrists_visible')


def xywh(box):
    return [box[k] for k in 'xywh']


def label_groups(row):
    """Return GT indices or index pairs for one pose11 row, without predictions."""
    gt = row['gt']
    labels = {name: [] for name in PEOPLE + PAIRS}
    labels.update(geometry([xywh(b) + [0] for b in gt], row['width'], row['height']))
    for i, b in enumerate(gt):
        points = b['keypoints']
        v = points[2::3]
        if len(points) != 51 or any(k not in (0, 1, 2) for k in v):
            raise ValueError(f"Malformed COCO keypoints in image {row['id']}, person {i}")
        # COCO 0 = unlabelled, 1 = labelled but invisible, 2 = visible.
        # The first five landmarks are the nose, two eyes and two ears.
        labels['all'].append(i)
        labels[HEAD[max(v[:5])]].append(i)
        flags = dict(nose_visible=v[0] == 2, eye_visible=2 in v[1:3],
                     ear_visible=2 in v[3:5], top_edge=b['y'] <= 1,
                     occluded=v.count(1) >= 3)
        for name in ('small', 'near', 'seated', 'standing'):
            flags[name] = b[name]
        for name, member in flags.items():
            if member:
                labels[name].append(i)
    visible = set(labels['head_visible'])
    for name in ('small', 'overlap'):
        labels['head_visible_' + name] = [i for i in labels[name] if i in visible]
    for i, j in labels['adjacent']:
        n = (i in visible) + (j in visible)
        labels[PAIR_VISIBILITY[n]].append([i, j])
        if close_wrists(gt[i], gt[j]):
            labels['wrists'].append([i, j])
            if n == 2:
                labels['wrists_visible'].append([i, j])
    return labels


def match_image(row, boxes):
    """Return (matched indices, ignored count) for descending XYWH-score boxes."""
    return match(boxes, list(map(xywh, row['gt'])), list(map(xywh, row['ignore'])))


def load_pose(folder, split):
    path = folder / (split + '.json')
    if split == 'dev11' and not path.exists():
        path = folder / 'dev9.json'
    rows = json.loads(path.read_text())
    data = {f"{split}{r['id']:012d}": (r, label_groups(r)) for r in rows}
    if not data or len(data) != len(rows):
        raise ValueError(f'Empty split or duplicate IDs in {path}')
    return data


def measure(doc, data, threshold=None, subset=False):
    """Check saved upright counts first, then match once against all people."""
    rows, m = doc['rows'], doc['metrics']
    keys = [r['key'] for r in rows]
    keep = set(keys)
    expected = [key for key in data if key in keep] if subset else list(data)
    if not keys or keys != expected or len(keys) != m['images']:
        raise ValueError(f"Wrong image count, IDs or order for {m['tag']} {m['set']}")
    totals = Counter()
    counts = {name: Counter() for name in PEOPLE + PAIRS}
    for pred in rows:
        row, labels = data[pred['key']]
        upright = dict(key=pred['key'], width=row['width'], height=row['height'],
                       gt=[xywh(b) for b in row['gt'] if b['standing']],
                       ignore=[xywh(b) for b in row['ignore'] + row['gt'] if not b.get('standing')])
        boxes = pred['boxes']
        # Check even the rows that a further score cutoff would discard.
        if any(len(b) != 5 or not all(map(math.isfinite, b)) or min(b[2:4]) <= 0 for b in boxes):
            raise ValueError(f"Malformed detection for {pred['key']}")
        verify(pred, upright, boxes_only='inter' not in pred)
        totals.update(n=pred['n'], tp=pred['tp'], fp=pred['fp'], all=len(boxes))
        if threshold is not None:
            boxes = [b for b in boxes if b[4] >= threshold]
        hits, ignored = match_image(row, boxes)
        counts['all'].update(ignored=ignored, FP=len(boxes)-len(hits)-ignored)
        for name, c in counts.items():
            # A person can be in several pairs but contributes only once to
            # individual recall in each group. Each pair contributes separately.
            if name in PAIRS:
                members = set()
                for i, j in labels[name]:
                    c[('neither', 'one', 'both')[(i in hits)+(j in hits)]] += 1
                    members.update((i, j))
                c['pairs'] += len(labels[name])
            else:
                members = set(labels[name])
            c.update(images=name == 'all' or bool(members), n=len(members), TP=len(members & hits))
    totals['fn'] = totals['n'] - totals['tp']
    if any(m[k] != v for k, v in totals.items()):
        raise ValueError(f"Inconsistent saved counts for {m['tag']} {m['set']}")
    return counts


def summary(paths, folder, threshold=None, subset=False):
    out = io.StringIO()
    writer = csv.writer(out, lineterminator='\n')
    writer.writerow('split model threshold group images n TP FP FN ignored precision recall F1 pairs both one neither both_pct'.split())

    def emit(split, model, counts):
        for name, c in counts.items():
            n, tp, fp = c['n'], c['TP'], c['FP']
            full = name == 'all'
            pair = [c[k] for k in ('pairs', 'both', 'one', 'neither')] if name in PAIRS else ['']*4
            writer.writerow([split, model, threshold, name, c['images'], n, tp, fp if full else '',
                             n-tp, c['ignored'] if full else '', percent(tp, tp+fp) if full else '',
                             percent(tp, n), percent(2*tp, n+tp+fp) if full else '',
                             *pair, percent(c['both'], c['pairs'])])

    pose, results = {}, {}
    for path in paths:
        doc = json.loads(path.read_text())
        split, model = doc['metrics']['set'], doc['metrics']['tag']
        if split not in ('dev9', 'dev11', 'val8', 'check8'):
            raise ValueError(f'Unknown COCO split in {path}')
        if split not in pose:
            pose[split] = load_pose(folder, split)
        group = results.setdefault(model, {})
        if split in group:
            raise ValueError(f'Duplicate prediction set for {model} {split}')
        group[split] = measure(doc, pose[split], threshold, subset)
        emit(split, model, group[split])
    for model, group in results.items():
        if 'val8' in group and 'check8' in group:
            emit('val8+check8', model, {k: group['val8'][k] + group['check8'][k] for k in PEOPLE + PAIRS})
    return out.getvalue()


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('--pose-dir', type=Path, required=True, help='directory from corpus/pose11.py')
    cli.add_argument('--output', type=Path, help='CSV output (default: stdout)')
    cli.add_argument('--threshold', type=float, help='optional further cutoff on saved scores')
    cli.add_argument('--subset', action='store_true', help='allow ordered subsets of the specified splits')
    cli.add_argument('predictions', type=Path, nargs='+', help='one eval/run.cjs JSON per model and split')
    args = cli.parse_args()
    if not __debug__:
        cli.error('Run without -O so all checks execute')
    if args.threshold is not None and not math.isfinite(args.threshold):
        cli.error('The threshold must be finite')
    text = summary(args.predictions, args.pose_dir, args.threshold, args.subset)
    if args.output:
        args.output.write_text(text)
    else:
        print(text, end='')


if __name__ == '__main__':
    main()
