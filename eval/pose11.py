"""Re-score saved predictions on all non-crowd persons at least 32 px tall.

Run with --extract DIR to compact the lists from corpus/pose11.py. Run without
arguments to regenerate the CSV, or --check to verify it. Percentages are
micro-averaged. Group tags can overlap. Controls are included only in bgtest8
and all. A control detection is counted as an FP against the empty annotations.
"""
import argparse
from collections import Counter
import csv
import io
import json
import math
from pathlib import Path

from report11 import ROOT, overlap, read, verify

SIZES = {'val8': 200, 'check8': 300, 'bgtest8': 150}
# From v13 on, the saved rows contain boxes only. Both reports use these
# presets. v24 keeps v23fast and the earlier support/off results unchanged.
# v25.3 was run again in every preset, because its SIMD engine rounds differently.
BOX_MODELS = (
    'v13', 'v131.2', 'v14', 'v141.2', 'v15', 'v151.2', 'v16', 'v161.2',
    'v17', 'v171.2', 'v18', 'v181.2', 'v19', 'v191.2', 'v20', 'v201.2',
    'v21', 'v211.2', 'v21support', 'v22', 'v221.2', 'v22support', 'v22off',
    'v23', 'v231.2', 'v24', 'v241.2', 'v22fast', 'v23fast',
    'v25.3', 'v25.31.2', 'v25.3support', 'v25.3off', 'v25.3fast',
)
BOX_TAGS = {model.removesuffix('1.2') for model in BOX_MODELS}
MODELS = ('v8', 'v11', 'v11fast', 'v11wide', 'v11wide1.2', 'v11plus', 'v11plus1.2',
          'v12', 'v121.2', *BOX_MODELS)
GROUPS = ('small', 'near', 'seated', 'standing')
TRUTH = ROOT / 'pose11-boxes.json'
SUMMARY = ROOT / 'pose11-summary.csv'


def compact(folder):
    """Store XYWH and a bit per group, without keypoints or local paths."""
    data = {'groups': list(GROUPS)}
    for split in SIZES:
        data[split] = []
        for row in json.loads((folder / (split + '.json')).read_text()):
            gt = []
            for b in row['gt']:
                if not all(isinstance(b[g], bool) for g in GROUPS):
                    raise ValueError('Expected Boolean group labels')
                flags = sum(b[g] << j for j, g in enumerate(GROUPS))
                gt.append([b[k] for k in 'xywh'] + [flags])
            ignore = [[b[k] for k in 'xywh'] for b in row['ignore']]
            data[split].append(dict(id=row['id'], height=row['height'], gt=gt, ignore=ignore))
    return data


def validate(data):
    """Check the image order and box inventory against the original split."""
    assert data['groups'] == list(GROUPS)
    assert set(data) == {'groups', *SIZES}
    for split, size in SIZES.items():
        rows = data[split]
        assert len(rows) == len({r['id'] for r in rows}) == size
        if split == 'bgtest8':
            assert all(not r['gt'] and not r['ignore'] for r in rows)
            assert [r['id'] for r in rows] == [r['id'] for r in read('v8-bgtest8')['rows']]
            continue
        for r, original in zip(rows, read(split + '-boxes'), strict=True):
            assert original['key'] == f"{split}{r['id']:012d}"
            assert r['height'] == original['height']
            standing = []
            other = list(map(tuple, r['ignore']))
            for x, y, w, h, flags in r['gt']:
                assert type(flags) is int and 0 <= flags < 1 << len(GROUPS) and h >= 32
                assert bool(flags & 1) == (h < 75)
                assert bool(flags & 2) == (h >= .60 * r['height'])
                if flags & 8:
                    standing.append([x, y, w, h])
                else:
                    other.append((x, y, w, h))
            assert standing == original['gt']
            assert Counter(other) == Counter(map(tuple, original['ignore']))


def match(boxes, gt, ignore):
    """One global assignment before counting any subgroup, as in eval/run.cjs."""
    hits, ignored = set(), 0
    last = math.inf
    for box in boxes:
        assert len(box) == 5 and all(math.isfinite(x) for x in box)
        assert box[2] > 0 and box[3] > 0 and box[4] <= last
        last = box[4]
        value, index = max(((overlap(box, b), i) for i, b in enumerate(gt)
                            if i not in hits), default=(0, -1))
        if value >= .5:
            hits.add(index)
        elif any(overlap(box, b) >= .5 for b in ignore):
            ignored += 1
    return hits, ignored


def predictions(split, model):
    """Strict presets reuse saved detections and only change the score cutoff."""
    tag = model.removesuffix('1.2')
    doc = read(tag + '-' + split)
    metrics = doc['metrics']
    if split == 'bgtest8':
        assert metrics['name'] == tag
    else:
        assert (metrics['set'], metrics['tag']) == (split, tag)
        if tag in BOX_TAGS:
            assert not {'IoU', 'oracle'}.intersection(metrics)
    return doc


def selected(boxes, model):
    return [b for b in boxes if b[4] >= 1.20] if model.endswith('1.2') else boxes


def measure(split, model, truth):
    tag = model.removesuffix('1.2')
    doc = predictions(split, model)
    rows, m = doc['rows'], doc['metrics']
    assert len(rows) == m['images'] == len(truth)
    controls = split == 'bgtest8'
    counts = Counter(images=len(rows), bg_images=len(rows) if controls else 0)
    if not controls:
        original = read(split + '-boxes')
    for i, (row, ref) in enumerate(zip(rows, truth, strict=True)):
        boxes = row['boxes']
        if controls:
            assert row['id'] == ref['id'] and row['count'] == len(boxes)
            boxes = [[b[k] for k in ('x', 'y', 'w', 'h', 'score')] for b in boxes]
        else:
            # Verify the saved upright-only counts, then reassign from scratch.
            verify(row, original[i], boxes_only=tag in BOX_TAGS)
        boxes = selected(boxes, model)
        if controls:
            counts['bg_positive'] += bool(boxes)
            counts['bg_boxes'] += len(boxes)
        gt = ref['gt']
        hits, ignored = match(boxes, gt, ref['ignore'])
        counts.update(n=len(gt), TP=len(hits), ignored=ignored, FP=len(boxes)-len(hits)-ignored)
        for j, group in enumerate(GROUPS):
            members = {k for k, b in enumerate(gt) if b[4] & (1 << j)}
            counts[group] += len(members)
            counts[group+'_TP'] += len(hits & members)
    if controls:
        assert sum(r['count'] > 0 for r in rows) == m['positive']
        assert sum(r['count'] for r in rows) == m['boxes']
    else:
        assert sum(len(r['boxes']) for r in rows) == m['all']
        assert counts['standing'] == m['n']
        assert (sum(r['tp'] for r in rows), sum(r['fp'] for r in rows)) == (m['tp'], m['fp'])
        assert m['fn'] == m['n'] - m['tp']
    return counts


def percent(a, b):
    return f'{100*a/b:.4f}' if b else ''


def summary(data):
    out = io.StringIO()
    writer = csv.writer(out, lineterminator='\n')
    writer.writerow('split model images n TP FP FN ignored precision recall F1'.split()
                    + [g+s for g in GROUPS for s in ('', '_TP', '_recall')]
                    + ['bg_images', 'bg_positive', 'bg_boxes'])

    def emit(split, model, c):
        tp, fp, n = c['TP'], c['FP'], c['n']
        row = [split, model, c['images'], n, tp, fp, n-tp, c['ignored'],
               percent(tp, tp+fp), percent(tp, n), percent(2*tp, n+tp+fp)]
        for g in GROUPS:
            row.extend([c[g], c[g+'_TP'], percent(c[g+'_TP'], c[g])])
        writer.writerow(row + [c['bg_images'], c['bg_positive'], c['bg_boxes']])

    totals = {}
    for split in SIZES:
        models = (*MODELS, 'yolo11') if split == 'val8' else MODELS
        for model in models:
            totals[model, split] = measure(split, model, data[split])
            emit(split, model, totals[model, split])
    for model in MODELS:
        people = totals[model, 'val8'] + totals[model, 'check8']
        emit('val8+check8', model, people)
        emit('all', model, people + totals[model, 'bgtest8'])
    return out.getvalue()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument('--extract', type=Path, metavar='DIR')
    mode.add_argument('--check', action='store_true')
    if not __debug__:
        parser.error('Run without -O so all checks execute')
    args = parser.parse_args()
    data = compact(args.extract) if args.extract else json.loads(TRUTH.read_text())
    validate(data)
    if args.extract:
        TRUTH.write_text(json.dumps(data, separators=(',', ':'), allow_nan=False) + '\n')
        return
    text = summary(data)
    if args.check:
        if SUMMARY.read_text() != text:
            raise ValueError(f'Unexpected counts in {SUMMARY.name}')
    else:
        SUMMARY.write_text(text)
    print(text, end='')


if __name__ == '__main__':
    main()
