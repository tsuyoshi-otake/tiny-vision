"""Dev11 replay after gen19.cjs. Only the original v17 candidates train the rankers."""
import csv
import json
import math
import sys
from pathlib import Path

import numpy as np

from diagnose import TAGS, fit, label_groups, pack, score
from distance16 import GROUPS
from vote17 import ROOT, adjust, boxes, fine, match_image, overlap, readsplit, vote


def rank(name, extra, refs, limit):
    """Apply the same quantized, out-of-fold classifier to both candidate sets."""
    data = []
    for key in (name, extra):
        rows = json.loads(Path(key + '.json').read_text())
        assert [a['id'] for a in rows] == [r['id'] for r in refs]
        x = np.fromfile(key + '.f', '<f').reshape(-1, 153).astype(float)
        folds = np.repeat(np.arange(len(refs)) % 5, [len(a['peaks']) for a in rows])
        assert len(folds) == len(x) and np.isfinite(x).all()
        data.append((rows, x, folds, np.empty(len(x))))
    original, x, folds, _ = data[0]
    peaks = np.array([p for row in original for p in row['peaks']])
    active = peaks[:, 7] < limit
    y = np.where(active, peaks[:, 6], peaks[:, 5])
    for k in range(5):
        keep = (folds != k) & (y != -2)
        blob = pack(*fit(x[keep], y[keep] >= 0, ~active[keep]))
        for _, features, fold, values in data:
            values[fold == k] = score(features[fold == k], blob)
    for rows, _, _, values in data:
        it = iter(values)
        for row, base in zip(rows, original, strict=True):
            row['boxes'] = base['boxes']
            row['scores'] = [(None, next(it)) for _ in row['peaks']]
    return original, data[1][0]


def append_maxima(row, alt, pred, cfg):
    # Start with v18's accepted, size-adjusted boxes. Suppress covered peaks
    # before comparing the remaining A maxima against one another.
    limit = cfg[2]/100
    base = alt['boxes']
    group = np.clip(math.log1p(len(base))-cfg[24]/100, 0, 1)
    candidates = []
    for p, (_, z) in zip(alt['peaks'], alt['scores'], strict=True):
        if p[7] >= limit:
            continue
        near = np.clip((p[3]/row['height']-cfg[19]/100)*cfg[20], 0, 1)
        far = np.clip((cfg[22]-p[3])/cfg[23], 0, 1)
        head = np.clip(p[8]-cfg[6]/100, 0, cfg[7])
        z += cfg[4]/100 + cfg[21]/100*far*group + (cfg[5]+cfg[18]*near)/100*head - .40
        if z >= 0:
            candidates.append([*p[:4], .7+z])
    for p in sorted(candidates, key=lambda b: -b[4]):
        if all(overlap(p, q) < limit for q in pred):
            pred.append(p)
    pred.sort(key=lambda b: -b[4])


def main():
    refs = readsplit('dev')
    cfg = (ROOT/'release/vision-5k-v18.bin').read_bytes()[4761:4791]
    limit = cfg[2]/100
    a, local = rank(TAGS[0], 'max19', refs, limit)
    b, wide = rank(TAGS[1], 'wide19', refs, limit)
    extras = fine(refs, cfg, None)
    codes = [13, 10, 11, 13, 11]  # Original v17 fold codes from vote17.py.
    groups = list(map(label_groups, refs))
    out = csv.writer(sys.stdout, lineterminator='\n')
    out.writerow(['method', 'TP', 'FP', 'FN', 'bgFP', 'F1_pct', *GROUPS])
    for name, use_a, use_b in [('v18', False, False), ('B32', False, True),
                               ('A-max', True, False), ('both', True, True)]:
        tp = fp = fn = bg = 0
        counts = dict.fromkeys(GROUPS, 0)
        for i, row in enumerate(refs):
            left = a[i]
            right = wide[i] if use_b and len(left['boxes']) >= 3 else b[i]
            pred = boxes(row, left, right, cfg, extras[i])
            base = {tuple(q[k] for k in ('x', 'y', 'w', 'h', 'score')) for q in left['boxes']}
            pred = [adjust(p, vote(p, (left, right), limit), codes[i % 5], row)
                    if tuple(p) in base else p for p in pred]
            if use_a:
                append_maxima(row, local[i], pred, cfg)
            hit, skip = match_image(row, pred)
            tp += len(hit)
            fn += len(row['gt'])-len(hit)
            fp += len(pred)-len(hit)-skip
            if not row['gt']:
                bg += len(pred)-skip
            for key, ids in groups[i].items():
                if key in ('adjacent', 'wrists'):
                    counts[key] += sum(j in hit and k in hit for j, k in ids)
                elif key in counts:
                    counts[key] += len(hit.intersection(ids))
        out.writerow([name, tp, fp, fn, bg, round(200*tp/(2*tp+fp+fn), 4), *counts.values()])


if __name__ == '__main__':
    main()
