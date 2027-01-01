"""Fit the P28S score for residual B proposals on the calibration split only."""
import argparse
import hashlib
import json
from math import exp, log, log1p
from pathlib import Path
import struct
import sys
import zlib
import numpy as np
from scipy.optimize import minimize
from scipy.special import expit

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / 'train' / 'wide26'))
from head import hits
from lists import PORTABLE_SHA

SHIFTS = (17, 37, 47, 71)
# Original counts required for Lite / learned additions, Lite score and IoU
# settings, classifier threshold in 1/200, minimum raw score in -1/10.
DECISIONS = (3 * 16 + 2, 100, 10, 115, 35)


def iou(a, b):
    area = 1.
    for t, d in zip('xy', 'wh'):
        area *= max(0, min(a[t] + a[d], b[t] + b[d]) - max(a[t], b[t]))
    return area / (a['w'] * a['h'] + b['w'] * b['h'] - area)


def features(b, base, original, width, height):
    x, y, w, h, score = (b[k] for k in ('x', 'y', 'w', 'h', 'score'))
    cx, cy = x + w / 2, y + h / 2
    near = above = total = close = strong = rank = aligned = 0.
    for a in base:
        dx = (a['x'] + a['w'] / 2 - cx) / h
        dy = (a['y'] + a['h'] / 2 - cy) / h
        dh = log(a['h'] / h)
        near = max(near, iou(a, b))
        z = exp(-5 * dh * dh - 12 * dy * dy)
        above += exp(-5 * dx * dx - 5 * dh * dh) * (dy < 0)
        aligned = max(aligned, z)
        close = max(close, z * exp(-dx * dx))
        total += z
        strong = max(strong, a['score'])
        rank += a['score'] > score
    best = match = support = count = 0.
    for a in original:
        u = iou(a, b)
        if u > best:
            best, match = u, a['score']
        count += u > .25
        support = max(support, u / (1 + exp(-a['score'])))
    return np.clip([
        (score + 2) / 2, log(w / h / .41), log(h / 130), log(h / height / .32),
        cy / height * 2 - 1, abs(cx / width - .5) * 2, min(1, min(x, width - x - w) / w),
        min(1, y / h), min(1, (height - y - h) / h), 1.,
        log1p(len(base)), near * 3, log1p(above), aligned, close, log1p(total),
        strong / 3, rank / (len(base) + 1), count / 2, support * 2,
        best, (score + 1.5) / 2, b['patch'] / 3, b['q'] / 3, b['peak'], b['mass'] - 1.6,
        best * match, near == 0, len(base) == 0, score > -1
    ], -2., 2.)


def samples(rows, folder):
    for row in rows:
        grid = json.loads((folder / (str(row['id']) + '.bin')).read_text())
        assert grid['id'] == row['id']
        original = grid['original']
        base = sorted((b for b in original if b['score'] >= .7), key=lambda b: -b['score'])
        seen = hits(row, base)
        free = [g for i, g in enumerate(row['gt']) if i not in seen]
        for b in sorted(grid['legacy'], key=lambda b: -b['score']):
            if b['score'] < -DECISIONS[4] / 10 or any(iou(b, a) > .36 for a in base):
                continue
            positive = any(iou(b, g) >= .5 for g in free)
            if not positive and any(iou(b, g) >= .5 for g in row['ignore']):
                continue
            yield features(b, base, original, row['width'], row['height']), positive


def expand(x):
    # Each row is ten signed, wrapping 64-bit powers of a printable character.
    table = np.power(np.arange(32, 127, dtype=np.uint64)[:, None],
                     np.arange(11, 21, dtype=np.uint64)[None, :]).view(np.int64)
    table = table.astype('f') * np.float32(2.0**-63)
    h = np.arange(71)
    u = np.vstack([np.hstack((table[h], table[(h + a) % 95], table[(h + b) % 95]))
                   for a, b in zip(SHIFTS[::2], SHIFTS[1::2])])
    return np.column_stack((x, np.minimum(np.abs(x @ u.T), 5.))).astype(float)


def train(x, y):
    mean = x.mean(0)
    std = x.std(0).clip(.125)
    x = np.ascontiguousarray((x - mean) / std)

    def loss(w):
        z = x @ w[:-1] + w[-1]
        g = expit(z) - y
        cost = np.sum(np.logaddexp(0, z) - z * y) + 5 * (w[:-1] @ w[:-1])
        return cost, np.r_[g @ x + 10 * w[:-1], g.sum()]

    fit = minimize(loss, np.zeros(173), jac=True, method='L-BFGS-B',
                   options={'maxiter': 150, 'ftol': 1e-9})
    if not fit.success:
        raise ValueError(fit.message)
    a = fit.x[:-1] / std
    codes, scales, weights = [], [], []
    for part in (a[:30], a[30:]):
        byte = int(np.clip(np.ceil(128 + 12 * np.log2(max(1e-6, max(abs(part)) / 127))), 0, 255))
        scale = 2**((byte - 128) / 12)
        q = np.rint(part / scale).clip(-127, 127)
        codes.extend(q)
        scales.append(byte)
        weights.extend(q * scale)
    bias = fit.x[-1] - np.array(weights) @ mean
    return np.array(codes, 'i1').tobytes() + bytes(scales) + struct.pack('<f', bias)


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    for key in ['manifest', 'folder', 'out']:
        p.add_argument(key, type=Path)
    p.add_argument('--linear', action='store_true',
                   help='control: refit on the 30 raw inputs with the 142 projections disabled')
    args = p.parse_args()
    rows = json.loads(args.manifest.read_text())
    portable = [{k: v for k, v in row.items() if k != 'file'} for row in rows]
    digest = hashlib.sha256(json.dumps(portable, separators=(',', ':')).encode()).hexdigest()
    if digest != PORTABLE_SHA['cal']:
        p.error('Expected the calibration manifest from wide26/lists.py')
    X, Y = zip(*samples(rows, args.folder))
    design = expand(np.asarray(X, 'f'))
    if args.linear:
        design[:, 30:] = 0.
    scorer = train(design, np.asarray(Y, float))
    if args.linear:
        assert not any(scorer[30:172])
    original = (ROOT / 'release' / 'vision-5k-v25.bin').read_bytes()
    data = original + b'P28S' + scorer + bytes(SHIFTS) + bytes(DECISIONS)
    data += struct.pack('<I', zlib.crc32(data))
    assert len(data) == 5000
    args.out.write_bytes(data)
    print('candidates', len(Y), 'positives', sum(Y), 'bytes', len(data), hashlib.sha256(data).hexdigest())
