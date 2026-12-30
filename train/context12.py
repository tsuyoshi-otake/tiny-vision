"""Train the 68-byte v12 context scorer from train/context12.cjs output.

python train/context12.py /tmp/context12.json /tmp/score.bin
"""
import argparse
import json
import os
from pathlib import Path

os.environ['OPENBLAS_NUM_THREADS'] = '1'
os.environ['OMP_NUM_THREADS'] = '1'
os.environ['MKL_NUM_THREADS'] = '1'

import numpy as np
from scipy.optimize import minimize
from scipy.special import expit


def fit(x, y):
    mean = x.mean(0)
    sd = x.std(0).clip(.12)
    a = np.c_[np.ones(len(y)), (x - mean) / sd]

    def objective(v):
        z = a @ v
        penalty = 15 * v
        penalty[0] = 0
        loss = np.logaddexp(0, (1 - 2*y) * z).sum() + .5 * v @ penalty
        return loss, a.T @ (expit(z) - y) + penalty

    result = minimize(objective, np.zeros(49), jac=True, method='L-BFGS-B',
                      options={'ftol': 1e-12})
    if not result.success:
        raise ValueError(result.message)
    # Undo feature standardization and adjust the intercept for quantization.
    weights = result.x[1:] / sd
    scale = np.float32(max(abs(weights)) / 127)
    q = np.rint(weights / scale).astype('i1')
    bias = np.float32(result.x[0] - mean @ (scale * q.astype(float)))
    # Fixed operating points selected by three-fold development scoring.
    # Zoom candidates contribute to the fit but keep their original score at runtime.
    cuts = np.array([-.55, -.8, -.75])
    tail = np.array([scale, *(bias - cuts), .5], '<f4')
    return q.tobytes() + tail.tobytes()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('features', type=Path)
    parser.add_argument('dest', type=Path)
    args = parser.parse_args()
    rows = json.loads(args.features.read_text())
    if len(rows) != 617 or any(r['fold'] != j % 4 for j, r in enumerate(rows)):
        raise ValueError('Expected the 617 dev11 images in shuffled fold order')
    # Reserve the same 155 development photos for comparison. Skip ignored boxes.
    boxes = [b for r in rows if r['fold'] for b in r['boxes'] if b['y'] >= 0]
    x = np.array([b['f'] for b in boxes])
    y = np.array([b['y'] for b in boxes])
    if x.shape != (975, 48) or y.sum() != 169 or not np.isfinite(x).all():
        raise ValueError('Unexpected dev11 features or target count')
    data = fit(x, y)
    args.dest.write_bytes(data)
    print(len(boxes), 'candidates,', len(data), 'bytes')


if __name__ == '__main__':
    main()
