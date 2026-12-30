"""Train an experimental v12 patch head and check it on development folds."""
import argparse
import hashlib
import json
from pathlib import Path

from detail12 import fit, np


def samples(rows, weak_only=False):
    fields = ['data'] if weak_only else ['data', 'strong']
    examples = [b for name in fields for row in rows for b in row[name] if b['y'] >= 0]
    x = np.array([b['f'] for b in examples])
    y = np.array([b['y'] for b in examples])
    if x.shape != (len(y), 612) or not np.isfinite(x).all():
        raise ValueError('Unexpected feature matrix')
    return x, y


def logloss(blob, x, y):
    # Only the additional candidates are evaluated. The training-only
    # strong flag is zero. Use raw logits before the inference margin.
    assert len(blob) == 627 and not x[:, 51].any()
    scales = np.frombuffer(blob, '<f4', offset=611)
    w = np.frombuffer(blob, 'i1', count=611) * np.repeat(scales[:3].astype(float), [51, 448, 112])
    z = np.delete(x, 51, axis=1) @ w + scales[3]
    return (np.logaddexp(0, z) - z*y).sum()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('dev', type=Path, help='train/detail12.cjs output')
    parser.add_argument('extra', type=Path, help='train/shibuya.cjs output with --flip dataset')
    parser.add_argument('dest', type=Path, help='new experimental 627-byte head')
    args = parser.parse_args()
    if hashlib.sha256(args.dev.read_bytes()).hexdigest() != '20748e5274e0ac97cd1513e48d56cbf66204411a971a0716c0f9aa7ffe619b53':
        raise ValueError('Expected the original v12 development rows')
    dev = json.loads(args.dev.read_text())
    extra = json.loads(args.extra.read_text())
    original = [row for row in extra if not row['id'].endswith('-flip.png')]
    if len(extra) != 48 or len(original) != 24 or sum(r['persons'] for r in extra) != 1132:
        raise ValueError('Expected the 24 demo images and 24 reflections')
    print('extra training examples', len(samples(extra)[1]), 'positive', int(samples(extra)[1].sum()))
    sums, n = np.zeros(3), 0
    # All variants are scored on identical development proposals. Never put
    # a Shibuya frame or its reflection in a validation fold.
    groups = [[], original, extra]
    for fold in range(5):
        train = [r for i, r in enumerate(dev) if i % 5 != fold]
        x, y = samples(dev[fold::5], weak_only=True)
        n += len(y)
        for k, more in enumerate(groups):
            sums[k] += logloss(fit(*samples(train+more)), x, y)
    print(n, 'dev candidates, log loss (base / +demo / +demo and flip)', *(sums/n).round(6))
    blob = fit(*samples(dev+extra))
    print(len(blob), 'bytes', hashlib.sha256(blob).hexdigest())
    with args.dest.open('xb') as f:
        f.write(blob)


if __name__ == '__main__':
    main()
