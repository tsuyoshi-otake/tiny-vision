"""Dev11 verification and fit. Run after gen20.cjs from the v19 work directory."""
import argparse
import json
from pathlib import Path

import numpy as np
from scipy.optimize import minimize
from scipy.special import expit, logit

from peaks19 import ROOT, TAGS, adjust, append_maxima, boxes, fine, label_groups, match_image, rank, readsplit, vote


def fit(x, y):
    mu = x.mean(0)
    sd = x.std(0).clip(.06)
    z = np.c_[(x-mu)/sd, np.ones(len(y))]

    def objective(w):
        v = z@w
        grad = z.T@(expit(v)-y)
        grad[:-1] += 30*w[:-1]
        return np.logaddexp(0, v).sum()-v@y+15*(w[:-1]@w[:-1]), grad

    sol = minimize(objective, np.zeros(z.shape[1]), jac=True, method='L-BFGS-B',
                   options={'ftol': 1e-11})
    if not sol.success:
        raise ValueError(sol.message)
    w = sol.x[:-1]/sd
    scale = np.float32(abs(w).max()/127)
    codes = np.rint(w/scale).astype('i1')
    return codes.tobytes()+np.array([scale, sol.x[-1]-mu@w], '<f').tobytes()


def verify(x, y, groups):
    scores = np.empty(len(x))
    for k in range(5):
        test = groups == k
        train = ~test & (y != -2)
        blob = fit(x[train], (y[train] >= 0).astype(float))
        scale, bias = np.frombuffer(blob, '<f', count=2, offset=135)
        scores[test] = x[test]@np.frombuffer(blob, 'i1', count=135)*scale+bias
    return scores


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path)
    parser.add_argument('--repeat', action='store_true', help='also rotate the five splits ten times')
    args = parser.parse_args()
    refs = readsplit('dev')
    cfg = (ROOT/'release/vision-5k-v19.bin').read_bytes()[4761:4791]
    a, local = rank(TAGS[0], 'max19', refs, .36)
    b, wide = rank(TAGS[1], 'wide19', refs, .36)
    extras = fine(refs, cfg, None)
    codes = [13, 10, 11, 13, 11]
    # All input features come from frozen networks, patches and v13 boxes.
    x = np.fromfile('filter20.f64', '<d').reshape(-1, 135)
    ids = np.repeat(np.arange(len(refs)), [len(r['boxes']) for r in a])
    y = np.array([j for r in a for j in r['labels']])
    assert len(x) == len(ids) == len(y) and np.isfinite(x).all()
    large, threshold, edge, strong = 60, 20, 2, 170
    base_boxes = np.array([[q[k] for k in ('x', 'y', 'w', 'h', 'score')] for r in a for q in r['boxes']])
    left, top, width, height, confidence = base_boxes.T
    w = np.array([r['width'] for r in refs])[ids]
    h = np.array([r['height'] for r in refs])[ids]
    border = ((np.minimum(left, w-left-width) < edge/100*width) |
              (np.minimum(top, h-top-height) < edge/100*height))
    protected = border | (height >= large/100*h) | (confidence >= strong/100)

    def select(folds):
        return protected | (verify(x, y, folds[ids]) >= logit(threshold/100))

    keep = select(np.arange(len(refs)) % 5)
    if args.repeat:
        rng = np.random.default_rng(20)
        masks = [keep]+[select(rng.permutation(len(refs)) % 5) for _ in range(10)]
        removed = np.logical_not(masks)
        print('Mean base matches / unmatched boxes removed (11 splits)',
              np.round(removed[:, y >= 0].sum(1).mean(), 3), np.round(removed[:, y == -1].sum(1).mean(), 3))

    for tag in ('v19', 'filter'):
        counts = np.zeros((5, 10), int)
        for i, row in enumerate(refs):
            left = a[i]
            right = wide[i] if len(left['boxes']) >= 3 else b[i]
            pred = boxes(row, left, right, cfg, extras[i])
            base = [tuple(q[k] for k in ('x', 'y', 'w', 'h', 'score')) for q in left['boxes']]
            enabled = dict(zip(base, keep[ids == i], strict=True))
            result, drop = [], set()
            for p in pred:
                q = tuple(p)
                if q in enabled:
                    p = adjust(p, vote(p, (left, right), .36), codes[i % 5], row)
                    if not enabled[q]:
                        drop.add(tuple(p))
                result.append(p)
            append_maxima(row, local[i], result, cfg)
            if tag == 'filter':
                result = [p for p in result if tuple(p) not in drop]
            hit, skip = match_image(row, result)
            fp = len(result)-len(hit)-skip
            g = label_groups(row)
            counts[i % 5] += [len(hit), fp, fp if not row['gt'] else 0,
                *[len(hit.intersection(g[k])) for k in ('small', 'near', 'seated', 'edge', 'occluded')],
                *[sum(u in hit and v in hit for u, v in g[k]) for k in ('adjacent', 'wrists')]]
        tp, fp = counts.sum(0)[:2]
        print(tag, 'F1', round(200*tp/(1819+tp+fp), 4), 'TP FP bgFP small near seated edge occ pairs wrists',
              *counts.sum(0), 'fold TP/FP', counts[:, :2].tolist())
    if args.output:
        blob = fit(x[y != -2], (y[y != -2] >= 0).astype(float)) + bytes([large, threshold, edge, strong])
        assert len(blob) == 147
        args.output.write_bytes(blob)


if __name__ == '__main__':
    main()
