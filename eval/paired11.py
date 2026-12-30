"""Paired differences for the 500 people photos, resampling images within split."""
import csv
import json

import numpy as np

from pose11 import GROUPS, TRUTH, match, predictions, selected, validate
from report11 import ROOT


def pairs(truth, split, reference, model):
    old, new = (predictions(split, name)['rows'] for name in (reference, model))
    counts = []
    for a, b, r in zip(old, new, truth[split], strict=True):
        assert a['key'] == b['key'] == f"{split}{r['id']:012d}"
        gt = r['gt']
        left, right = selected(a['boxes'], reference), selected(b['boxes'], model)
        before, ig1 = match(left, gt, r['ignore'])
        after, ig2 = match(right, gt, r['ignore'])
        row = [len(gt), len(before), len(left)-ig1, len(after), len(right)-ig2]
        for i in range(len(GROUPS)):
            members = {j for j, g in enumerate(gt) if g[4] & (1 << i)}
            row.extend([len(members), len(members & (after-before)), len(members & (before-after))])
        counts.append(row)
    return np.array(counts)


def delta(counts):
    n, a, total_a, b, total_b, *groups = counts.T
    metrics = [2*b/(n+total_b) - 2*a/(n+total_a)]
    for i in range(0,len(groups),3):
        size, gained, lost = groups[i:i+3]
        metrics.append((gained-lost)/size)
    return 100*np.array(metrics)


def report():
    truth = json.loads(TRUTH.read_text())
    validate(truth)
    with (ROOT/'pose11-intervals.csv').open('w') as f:
        writer = csv.writer(f, lineterminator='\n')
        writer.writerow('model reference metric gained lost delta_pp p025 p975'.split())
        for model, reference in [('v11wide', 'v8'), ('v11wide', 'v11'),
                                 ('v11plus', 'v8'), ('v11plus', 'v11wide'),
                                 ('v12', 'v8'), ('v12', 'v11plus'), ('v13', 'v12'),
                                 ('v14', 'v13'), ('v141.2', 'v131.2'),
                                 ('v14', 'v14off'), ('v14strong', 'v14off'),
                                 ('v14strong', 'v14'),
                                 ('v15', 'v14'), ('v151.2', 'v141.2'),
                                 ('v16', 'v15'), ('v161.2', 'v151.2'),
                                 ('v17', 'v16'), ('v171.2', 'v161.2'),
                                 ('v18', 'v17'), ('v181.2', 'v171.2'),
                                 ('v19', 'v18'), ('v191.2', 'v181.2'),
                                 ('v20', 'v19'), ('v201.2', 'v191.2'),
                                 ('v21', 'v20'), ('v211.2', 'v201.2'), ('v21support', 'v21'),
                                 ('v22', 'v21'), ('v22support', 'v21support'), ('v22off', 'v19'),
                                 ('v23', 'v22'), ('v23fast', 'v22fast'),
                                 ('v24', 'v23'), ('v241.2', 'v231.2')]:
            rng = np.random.default_rng(9)
            combined = draws = 0
            for split in ['val8','check8']:
                rows = pairs(truth, split, reference, model)
                combined += rows.sum(axis=0)
                indices = rng.integers(len(rows),size=(5000,len(rows)))
                draws += rows[indices].sum(axis=1)
            point = delta(combined)
            lo, hi = np.percentile(delta(draws), [2.5,97.5], axis=1)
            for i, key in enumerate(['F1', *(g+'_recall' for g in GROUPS)]):
                changed = combined[3*i+3:3*i+5] if i else ['', '']
                writer.writerow([model, reference, key, *changed, *np.round([point[i], lo[i], hi[i]], 4)])
    print((ROOT/'pose11-intervals.csv').read_text())


if __name__ == '__main__':
    report()
