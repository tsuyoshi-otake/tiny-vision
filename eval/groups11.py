"""Check detection of nearby pairs and people with partial visibility.

--extract DIR reads COCO person lists from corpus/pose11.py, independently of
predictions. Saved labels are zero-based indices into pose11-boxes.json.
Close wrists do not establish hand-holding. Cropping, occlusion and overlap
are separate indicators and their groups can intersect.
"""
import argparse
import csv
import io
import json
import math
from collections import Counter
from itertools import combinations
from pathlib import Path

from pose11 import TRUTH, match, percent, predictions, selected, validate
from report11 import ROOT, overlap, read

LABELS = ROOT / 'groups11-labels.json'
SUMMARY = ROOT / 'groups11-summary.csv'
SPLITS = ('val8', 'check8')
PAIRS = ('adjacent', 'wrists')
GROUPS = (*PAIRS, 'edge', 'occluded', 'overlap')


def geometry(gt, width, height):
    edge, adjacent, shared = [], [], set()
    for i, (x, y, w, h, _) in enumerate(gt):
        if min(x, y, width-x-w, height-y-h) <= 1:
            edge.append(i)
    for i, j in combinations(range(len(gt)), 2):
        a, b = gt[i], gt[j]
        if overlap(a, b) >= .10:
            shared.update((i, j))
        h = max(a[3], b[3])
        dx = abs((a[0]+a[2]/2) - (b[0]+b[2]/2))
        dy = abs((a[1]+a[3]) - (b[1]+b[3]))
        if min(a[3], b[3]) >= .38*h and dy <= .23*h and .12*h <= dx <= .65*h:
            adjacent.append([i, j])
    return dict(edge=edge, adjacent=adjacent, overlap=sorted(shared))


def center(box):
    return box['x'] + box['w']/2


def wrists(box, other):
    """Visible wrists below the visible shoulders, toward the other person."""
    points = box['keypoints']
    shoulders = [(points[k], points[k+1]) for k in (15, 18) if points[k+2] == 2]
    if not shoulders:
        return
    sx, sy = (sum(v) / len(shoulders) for v in zip(*shoulders))
    direction = 1 if center(other) > center(box) else -1
    for k in (27, 30):
        x, y, v = points[k:k+3]
        if v == 2 and sy <= y < box['y'] + .82*box['h'] and direction*(x-sx) >= .015*box['h']:
            yield x, y


def close_wrists(a, b):
    lo, hi = sorted([center(a), center(b)])
    return any(lo < (p[0]+q[0])/2 < hi and math.dist(p, q) <= .08*(a['h']+b['h'])
               for p in wrists(a, b) for q in wrists(b, a))


def extract(folder, truth):
    labels = {}
    for split in SPLITS:
        source = json.loads((folder / (split+'.json')).read_text())
        labels[split] = []
        for r, ref in zip(source, truth[split], strict=True):
            gt = r['gt']
            assert r['id'] == ref['id'] and r['height'] == ref['height']
            assert [[b[k] for k in 'xywh'] for b in gt] == [b[:4] for b in ref['gt']]
            assert all(len(b['keypoints']) == 51 for b in gt)
            row = geometry(ref['gt'], r['width'], r['height'])
            row['occluded'] = [i for i, b in enumerate(gt) if b['keypoints'][2::3].count(1) >= 3]
            row['wrists'] = [[i,j] for i,j in row['adjacent'] if close_wrists(gt[i], gt[j])]
            labels[split].append(dict(id=r['id'], **row))
    return labels


def check_labels(labels, truth):
    assert set(labels) == set(SPLITS)
    for split in SPLITS:
        sizes = read(split+'-boxes')
        for row, ref, size in zip(labels[split], truth[split], sizes, strict=True):
            assert set(row) == {'id', *GROUPS} and row['id'] == ref['id']
            for name, ids in geometry(ref['gt'], size['width'], size['height']).items():
                assert row[name] == ids
            assert row['wrists'] == [p for p in row['adjacent'] if p in row['wrists']]
            assert row['occluded'] == [i for i in range(len(ref['gt'])) if i in row['occluded']]


def measure(split, model, truth, labels):
    doc = predictions(split, model)
    assert doc['metrics']['images'] == len(truth)
    counts = {name: Counter() for name in GROUPS}
    for pred, ref, row in zip(doc['rows'], truth, labels, strict=True):
        assert pred['key'] == f"{split}{ref['id']:012d}"
        # Match once against all people. A detection can never satisfy both
        # members of a pair, even if the predicted box overlaps both.
        found, _ = match(selected(pred['boxes'], model), ref['gt'], ref['ignore'])
        for name, c in counts.items():
            if name in PAIRS:
                members = set()
                for i, j in row[name]:
                    c[('neither', 'one', 'both')[(i in found)+(j in found)]] += 1
                    members.update((i, j))
                c['pairs'] += len(row[name])
            else:
                members = set(row[name])
            c.update(images=bool(members), persons=len(members), detected=len(members & found))
    return counts


def summary(truth, labels, models):
    out = io.StringIO()
    writer = csv.writer(out, lineterminator='\n')
    writer.writerow('split model group images persons detected recall_pct pairs both one neither both_pct'.split())

    def emit(split, model, counts):
        for name, c in counts.items():
            assert c['pairs'] == c['both'] + c['one'] + c['neither']
            pairs = [c[k] for k in ('pairs', 'both', 'one', 'neither')] if name in PAIRS else ['']*4
            writer.writerow([split, model, name, c['images'], c['persons'], c['detected'],
                             percent(c['detected'], c['persons']), *pairs, percent(c['both'], c['pairs'])])

    for model in models:
        totals = {name: Counter() for name in GROUPS}
        for split in SPLITS:
            counts = measure(split, model, truth[split], labels[split])
            emit(split, model, counts)
            for name in GROUPS:
                totals[name].update(counts[name])
        emit('val8+check8', model, totals)
    emit('val8', 'yolo11', measure('val8', 'yolo11', truth['val8'], labels['val8']))
    return out.getvalue()


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    mode = cli.add_mutually_exclusive_group()
    mode.add_argument('--extract', type=Path, metavar='DIR', help='write labels only')
    mode.add_argument('--check', action='store_true', help='verify the existing summary')
    mode.add_argument('--baseline-only', action='store_true', help='print v8 and v11wide only alongside YOLO, leave files unchanged')
    if not __debug__:
        cli.error('Run without -O so all checks execute')
    args = cli.parse_args()
    truth = json.loads(TRUTH.read_text())
    validate(truth)
    labels = extract(args.extract, truth) if args.extract else json.loads(LABELS.read_text())
    check_labels(labels, truth)
    if args.extract:
        LABELS.write_text(json.dumps(labels, separators=(',', ':'))+'\n')
        return
    models = ['v8', 'v11wide']
    if not args.baseline_only:
        models.extend(['v11plus', 'v12', 'v13', 'v131.2', 'v14', 'v141.2', 'v15', 'v151.2', 'v16', 'v161.2', 'v17', 'v171.2', 'v18', 'v181.2', 'v19', 'v191.2', 'v20', 'v201.2', 'v21', 'v211.2', 'v21support', 'v22', 'v221.2', 'v22support', 'v22off', 'v23', 'v231.2', 'v22fast', 'v23fast'])
    text = summary(truth, labels, models)
    if args.check:
        if SUMMARY.read_text() != text:
            raise ValueError(f'Unexpected counts in {SUMMARY.name}')
    elif not args.baseline_only:
        SUMMARY.write_text(text)
    print(text, end='')


if __name__ == '__main__':
    main()
