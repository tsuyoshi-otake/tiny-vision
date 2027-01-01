"""Train compact classifiers for missed-person proposals. Calibration split only."""
import argparse
import json
import hashlib
from pathlib import Path
import sys
import numpy as np
from scipy.special import expit

sys.path.insert(0, str(Path(__file__).resolve().parents[1]/'direct32'))
from calibration import rank, quantize, DIM


def contrast(y, ids, geom, guess, novel):
    """Pair a positive with high scoring, similarly shaped background in the same photo."""
    pairs = []
    cuts = np.flatnonzero(np.diff(ids))+1
    for start, end in zip(np.r_[0, cuts], np.r_[cuts, len(ids)]):
        neg = start+np.flatnonzero(y[start:end] == 0)
        if not len(neg):
            continue
        for i in start+np.flatnonzero(y[start:end]):
            dist = np.abs(geom[neg]-geom[i]).sum(axis=1)
            top = np.argsort(dist-guess[neg], kind='stable')[:4]
            pairs.extend([(i, j) for j in neg[top]] * (2 if novel[i] else 1))
    return np.asarray(pairs, int).reshape(-1, 2)


def quantized_score(x, blob):
    a = np.frombuffer(blob, dtype='u1')
    q = np.stack((a[:18] & 15, a[:18] >> 4), axis=1).ravel().astype(float)
    q[q >= 8] -= 16
    w = q*np.repeat(np.exp2((a[18:21].astype(float)-128)/12), 12)
    bias = int.from_bytes(blob[21:], 'little', signed=True)/256
    return x@w+bias


def train(folder, view):
    data = np.fromfile(folder/f'samples-{view}.bin', dtype='<f4').reshape(-1, 8+DIM).astype(float)
    ids, y, novel, small, wt, peers = data[:, :6].T
    geom, x = data[:, 6:8], data[:, 8:]
    assert np.isfinite(data).all() and np.all(np.diff(ids) >= 0)
    assert ids.max() < 1366 and (novel <= y).all()
    mu, std = x.mean(0), x.std(0).clip(min=.05)
    a = np.ascontiguousarray((x-mu)/std)
    empty = np.empty((0, DIM))
    first = rank.fit(a, y, wt, empty)
    z = a@first[:-1]+first[-1]
    p = contrast(y, ids, geom, z, novel)
    d = a[p[:, 0]]-a[p[:, 1]]
    stats = dict(view=view, samples=len(data), positive=int(y.sum()),
                 novel=int(novel.sum()), small=int(small.sum()), classifiers=[])
    # A historical agreement with B is unavailable for many of the new positives.
    # The two focus losses keep those positives from being dominated by duplicates.
    for key, weights, pairs in [
            ('plain', wt, empty),
            ('contrast', wt, d),
            ('novel', wt*(1+2*novel), d),
            ('hard', wt*(1+2*novel+(1-y)*3*expit(z+1)), d),
            ('group', wt*(1+novel+.5*small)*np.where(peers >= 2, 1., .35), d)]:
        theta = first if key == 'plain' else rank.fit(a, y, weights, pairs)
        blob = quantize(a, mu, std, theta, y, weights, pairs)
        assert len(blob) == 23
        logits = quantized_score(x, blob)
        assert np.isfinite(logits).all()
        (folder/f'{key}-{view}.bin').write_bytes(blob)
        stats['classifiers'].append(dict(key=key, pairs=len(pairs), sha256=hashlib.sha256(blob).hexdigest(),
            trainLoss=float(np.average(np.logaddexp(0, logits)-logits*y, weights=wt))))
    print(json.dumps(stats), flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('root', type=Path)
    parser.add_argument('views', nargs='+', type=int, choices=range(4))
    args = parser.parse_args()
    for v in args.views:
        train(args.root, v)
