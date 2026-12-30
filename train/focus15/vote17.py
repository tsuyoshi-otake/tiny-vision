"""Fit one byte for base-box size voting. Run from the focus15 work directory.

Use d15atss6 and d15focus2e10 .json + .f, fine17.json + .f64, and pose11/dev11.json only.
The five development folds are by photo index, as in distance16.py. The two
rankers and the size coefficient are refitted outside each prediction fold.
The optional binary uses all development photos, never a held-out benchmark.
"""
import argparse
import math
from pathlib import Path

import numpy as np
from scipy.special import expit

from fine17 import fine
from distance16 import ROOT, TAGS, boxes, branch, match_image, overlap, readsplit


def vote(box, streams, limit):
    """Use nearest unfiltered peak per branch. Missing votes have zero shift."""
    dw = dh = 0
    for row in streams:
        peak = max(row['peaks'], key=lambda p: overlap(box, p), default=None)
        if peak is not None and overlap(box, peak) >= limit:
            dw += math.log(peak[2]/box[2])
            dh += math.log(peak[3]/box[3])
    return dw/2, dh/2


def adjust(b, shift, code, row):
    w, h = (s * math.exp(code*t/128) for s, t in zip(b[2:4], shift))
    x, y = b[0]+(b[2]-w)/2, b[1]+(b[3]-h)/2
    left, top = max(0, x), max(0, y)
    return [left, top, min(row['width'], x+w)-left, min(row['height'], y+h)-top, b[4]]


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('--output', type=Path, help='save fitted code as a single byte')
    cli.add_argument('--fine', type=Path, help='save the 54-byte group classifier')
    args = cli.parse_args()
    refs = readsplit('dev')
    old = (ROOT/'release/vision-5k-v15.bin').read_bytes()
    cfg = (ROOT/'release/vision-5k-v16.bin').read_bytes()[-25:]
    cfg += bytes([0, 2, 4, 44, 65])
    additional = fine(refs, cfg, args.fine)
    limit = cfg[2]/100
    assert len(refs) == 617 and limit == .36
    streams = [branch(tag, old[i:i+165], refs, limit)
               for tag, i in zip(TAGS, (4230, 4395), strict=True)]
    # Train only on base outputs. The nearest GT is fixed before adjustments.
    # Smooth the .50 decision and penalize large changes in log widths/heights.
    grid = np.arange(65)
    utility = np.zeros((5, len(grid)))
    norms = np.zeros(5)
    counts = np.zeros(5)
    info = []
    for i, (r, a, b) in enumerate(zip(refs, *streams, strict=True)):
        pred = boxes(r, a, b, cfg)
        shifts = {}
        for box in a['boxes']:
            p = tuple(box[k] for k in ('x', 'y', 'w', 'h', 'score'))
            shift = vote(p, (a, b), limit)
            shifts[p] = shift
            g = max(a['gt'], key=lambda q: overlap(p, q), default=None)
            if g is None or overlap(p, g) < .25:
                continue
            u = np.array([overlap(adjust(p, shift, n, r), g) for n in grid])
            norms[i % 5] += np.dot(shift, shift)
            counts[i % 5] += 1
            utility[i % 5] += expit((u-.5)/.055)
        info.append((pred, boxes(r, a, b, cfg, additional[i]), shifts))
    def fit(use):
        penalty = 800*norms[use].sum()/counts[use].sum()*(grid/128)**2
        return int((utility[use].sum(0)-penalty).argmax())

    codes = [fit(np.arange(5) != k) for k in range(5)]
    full = fit(slice(None))
    print('fold codes', *codes, 'all-dev code', full)
    for name, sizes in [('v16', [0]*5), ('vote', codes), ('fine', [0]*5), ('v17', codes)]:
        tp = fp = fn = 0
        gains, losses = np.zeros(5, int), np.zeros(5, int)
        for i, (r, (previous, augmented, shifts)) in enumerate(zip(refs, info, strict=True)):
            orig, _ = match_image(r, previous)
            pred = augmented if name in ('v17', 'fine') else previous
            code = sizes[i % 5]
            changed = [adjust(p, shifts[tuple(p)], code, r) if code and tuple(p) in shifts else p
                       for p in pred]
            hits, ignored = match_image(r, changed)
            gains[i % 5] += len(hits-orig)
            losses[i % 5] += len(orig-hits)
            tp += len(hits)
            fp += len(pred)-len(hits)-ignored
            fn += len(r['gt'])-len(hits)
        print(name, 'OOF TP FP FN F1%', tp, fp, fn, round(200*tp/(2*tp+fp+fn), 4),
              'gains', *gains, 'losses', *losses)
    if args.output:
        args.output.write_bytes(bytes([full]))


if __name__ == '__main__':
    main()
