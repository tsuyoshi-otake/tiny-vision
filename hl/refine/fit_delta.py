"""python hl/refine/fit_delta.py TRAINSET RUN OUT.json, after extract-delta.cjs for both views."""
import os
for key in ('OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS', 'OMP_NUM_THREADS'):
    os.environ[key] = '1'

import json
import sys
from pathlib import Path
import numpy as np
from sklearn.linear_model import LogisticRegression

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / 'hybrid'))
from fit import inputs, matrix


def score(x, model):
    # Use float32 candidates for hard-negative selection during training.
    z = x @ model['coeff'][:-1] + model['coeff'][-1] + model['base']
    rows = np.arange(len(x))
    for tree in model['trees']:
        a = np.array([r if len(r) == 4 else [-1, r[0], i, i] for i, r in enumerate(tree)])
        ids = np.zeros(len(x), int)
        for _ in range(len(tree)):
            feat, cut, left, right = a[ids].T
            if feat.max() < 0:
                break
            ids = np.where(x[rows, feat.astype(int)] <= cut, left, right).astype(int)
        z += a[ids, 1]
    return .5*z


def train(source, folder, output):
    labels = json.loads((source / 'labels.json').read_bytes())
    model = json.loads((HERE / 'local.json').read_bytes())
    parts = [np.fromfile(folder / (n + '.f16'), dtype='<f2').reshape(-1, 168)
             for n in ('local', 'local-flip')]
    n = sum(map(len, parts))
    x = np.empty((n, 36), np.float32)
    y = np.full(n, -1, np.float32)
    i = 0
    for src, g, held in inputs(folder / 'local', labels, True):
        rec = json.loads((src / f"{g['id']:012d}.json").read_bytes())
        assert rec['id'] == g['id']
        rows = rec['rows']
        if not rows:
            continue
        s = slice(i, i + len(rows))
        i += len(rows)
        x[s] = [r['feats'] for r in rows]
        if not held:
            a = np.array([r['box'] for r in rows])
            match = matrix(a, g['gt']).max(1, initial=0) >= .5
            skip = matrix(a, g['ignore']).max(1, initial=0) >= .5
            y[s] = np.where(match, 1, np.where(skip, -1, 0))
    assert i == n
    use = (y >= 0) & (score(x, model) >= -4)
    x = np.column_stack((x, np.vstack(parts)))[use]
    assert np.isfinite(x).all()
    center = x.mean(0)
    scale = x.std(0).clip(.02)
    norm = ((x - center) / scale).clip(-12, 12)
    clf = LogisticRegression(C=.015, max_iter=100, tol=.00015).fit(norm, y[use])
    result = dict(center=center.tolist(), scale=scale.tolist(),
                  weights=clf.coef_[0].tolist(), intercept=float(clf.intercept_[0]))
    output.write_text(json.dumps(result, separators=(',', ':')) + '\n')
    print(n, 'rows, fit', np.bincount(y[use].astype(int)))


if __name__ == '__main__':
    train(*map(Path, sys.argv[1:]))
