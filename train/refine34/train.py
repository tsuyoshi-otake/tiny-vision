"""Fit 23-byte verifiers with out-of-fold predictions grouped by photo."""
import argparse
import hashlib
import json
from pathlib import Path
import sys
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]/'direct32'))
from calibration import rank, quantize, DIM

MODES = ('pooled', 'matched', 'shared', 'noProbe')
FOLDS = 5


def pairs(y, photo, geom, shared, score, primary):
    """Contrast similar boxes within one image and the same selection stage."""
    rows = []
    cuts = np.flatnonzero(np.diff(photo))+1
    for start, end in zip(np.r_[0, cuts], np.r_[cuts, len(y)]):
        neg = start+np.flatnonzero(y[start:end] == 0)
        for i in start+np.flatnonzero(y[start:end]):
            same = neg[primary[neg] == primary[i]]
            distance = np.abs(geom[same]-geom[i]).sum(axis=1)
            hard = np.argsort(distance-score[same], kind='stable')[:3]
            rows.extend([(i, j) for j in same[hard]] * (2 if shared[i] else 1))
    return np.asarray(rows, int).reshape(-1, 2)


def fit(data, mode):
    raw = data if mode == 'pooled' else data[data[:, 1] != 2]
    photo, group, primary, y, shared, wt = raw[:, :6].T
    x = raw[:, 8:].copy()
    assert x.shape[1] == DIM == 36
    if mode == 'noProbe':
        x[:, 24:30] = 0
    # Never include the group or the match annotation in the input vector.
    weights = wt*np.where(group == 2, .15, 1.)
    if mode in ('shared', 'noProbe'):
        weights *= 1+shared
    mu = np.average(x, axis=0, weights=weights)
    std = np.sqrt(np.average((x-mu)**2, axis=0, weights=weights)).clip(min=.06)
    a = np.ascontiguousarray((x-mu)/std)
    d = np.empty((0, DIM))
    theta = rank.fit(a, y, weights, d, reg=12.)
    if mode != 'matched':
        ids = pairs(y, photo, raw[:, 6:8], shared, a@theta[:-1], primary)
        d = a[ids[:, 0]]-a[ids[:, 1]]
        theta = rank.fit(a, y, weights, d, reg=12.)
    blob = quantize(a, mu, std, theta, y, weights, d)
    assert len(blob) == 23
    return blob, dict(photos=len(np.unique(photo)), examples=len(raw), primary=int(primary.sum()),
                      positive=int(y.sum()), shared=int(shared.sum()), pairs=len(d),
                      sha256=hashlib.sha256(blob).hexdigest())


def train(root, dest, aux, mode):
    data = np.fromfile(root/f'data-{aux}.bin', dtype='<f4').reshape(-1, 8+DIM).astype(float)
    assert np.isfinite(data).all() and (np.diff(data[:, 0]) >= 0).all()
    assert (data[:, 4] <= data[:, 3]).all() and data[:, 0].min() >= 0 and data[:, 0].max() < 1366
    results = []
    for fold in range(FOLDS+1):
        mask = data[:, 0] % FOLDS != fold
        if fold < FOLDS:
            assert not set(data[mask, 0]).intersection(data[~mask, 0])
        blob, stats = fit(data[mask], mode)
        results.append(dict(fold='full' if fold == FOLDS else fold, **stats))
        with (dest/f'{mode}-{aux}-{fold}.bin').open('xb') as f:
            f.write(blob)
    print(json.dumps(dict(aux=aux, mode=mode, runs=results)), flush=True)


if __name__ == '__main__':
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('root', type=Path)
    ap.add_argument('dest', type=Path)
    ap.add_argument('aux', type=int, choices=[0, 1])
    ap.add_argument('mode', choices=MODES)
    o = ap.parse_args()
    train(o.root, o.dest, o.aux, o.mode)
