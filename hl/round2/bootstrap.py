"""Paired image bootstrap of the change in micro F1, for reporting only."""
import csv, json, sys
from pathlib import Path
import numpy as np

seed = 20270102
rng = np.random.default_rng(seed)
with Path(sys.argv[1]).open() as f:
    rows = list(csv.DictReader(f))
assert len(rows) == len({r['id'] for r in rows}) == 700
fixed = [r for r in rows if r['split'] in ('val8', 'check8')]
fresh = [r for r in rows if r['split'] == 'fresh']
assert len(fixed) == 500 and len(fresh) == 200

def totals(sample):
    fields = ['people', 'old_tp', 'old_fp', 'newhl_tp', 'newhl_fp']
    x = np.array([[int(r[k]) for k in fields] for r in sample], dtype=np.int64)
    # Draw the same photo IDs for both detectors; retain all people in each photo.
    n = len(x)
    y = np.vstack([x[rng.integers(n, size=(100, n))].sum(axis=1) for _ in range(100)])
    return np.vstack((x.sum(axis=0), y))

def change(t):
    people, tp0, fp0, tp1, fp1 = t.T
    delta = 200 * (tp1/(people+tp1+fp1) - tp0/(people+tp0+fp0))
    return dict(deltaPoints=round(float(delta[0]), 4),
                percentile95Points=np.percentile(delta[1:], [2.5, 97.5]).round(4).tolist())

a, b = totals(fixed), totals(fresh)
print(json.dumps(dict(seed=seed, draws=10000, contrast='round2 minus round1, F1 percentage points',
    unit='paired image, resampled separately within fixed and fresh',
    fixed=change(a), fresh=change(b), combined=change(a+b)), indent=2))
