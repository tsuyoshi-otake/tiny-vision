"""Learn a peer classifier only on dev11. Run after gen22.cjs."""
import argparse
import csv
import json
import os
from pathlib import Path
import sys

import numpy as np
from scipy.optimize import minimize
from scipy.special import expit, logit

repo = Path(os.environ.get('TV_ROOT', Path(__file__).resolve().parents[2]))
sys.path.insert(0, str(repo/'train/guard21'))
from guard21 import (HEADER, PEOPLE, PAIRS, TAGS, Rank, adjust, append_maxima,
                     assignments, boxes, label_groups, match_image, metrics,
                     overlap, readsplit, rules, voting)


def fit(x, y):
    mu, sd = x.mean(0), x.std(0).clip(.07)
    a = np.c_[(x-mu)/sd, np.ones(len(x))]

    def objective(w):
        z = a@w
        g = a.T@(expit(z)-y)
        g[:-1] += 20*w[:-1]
        return (np.logaddexp(0, z)-y*z).sum()+10*w[:-1]@w[:-1], g

    sol = minimize(objective, np.zeros(a.shape[1]), jac=True, method='L-BFGS-B',
                   options={'ftol': 1e-10})
    if not sol.success:
        raise ValueError(sol.message)
    w = sol.x[:-1]/sd
    scale = np.float32(abs(w).max()/127)
    q = np.rint(w/scale).astype('i1')
    bias = sol.x[-1]-mu@(q.astype(float)*scale)
    return q.tobytes()+np.array([scale, bias], '<f').tobytes()


def targets(refs, rows, proposals):
    # Keep the targets independent of all fitted A/B/fine rankers and guard.
    y = []
    for v in proposals:
        i, p = int(v[0]), v[1:5]
        def hit(b):
            return overlap(p, [b[k] for k in 'xywh']) >= .5
        if any(hit(b) for j,b in enumerate(refs[i]['gt']) if j not in rows[i]['labels']):
            y.append(1.)
        elif any(hit(b) for b in refs[i]['ignore']):
            y.append(-1.)
        else:
            y.append(0.)
    return np.array(y)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path)
    parser.add_argument('--splits', type=int, choices=range(22), default=6)
    args = parser.parse_args()
    refs = readsplit('dev')
    rows = json.loads(Path(TAGS[0]+'.json').read_text())
    assert [r['id'] for r in rows] == [r['id'] for r in refs]
    proposals = np.fromfile('peers22.f64','<d').reshape(-1,90)
    settings = Path('peers22.cfg').read_bytes()
    size, margin, minimum, small, large, blend, *_ = settings
    index, x = proposals[:,0].astype(int), proposals[:,6:]
    y = targets(refs, rows, proposals)
    valid = y >= 0
    assert (len(y), valid.sum(), (y>0).sum()) == (2738,2731,258)
    if args.output:
        blob = fit(x[valid], y[valid])+settings
        assert len(blob) == 102
        args.output.write_bytes(blob)
    if not args.splits:
        return

    # v21 standard retains the v20 guard.
    model = (repo/'release/vision-5k-v20.bin').read_bytes()
    cfg, wide_at, guard = model[4761:4791], model[4845], model[4973:]
    limit = cfg[2]/100
    groups = list(map(label_groups, refs))
    a = Rank(refs, TAGS[0], cfg, 'max19')
    b = Rank(refs, TAGS[1], cfg, 'wide19')
    fine = Rank(refs, 'fine17', cfg)
    count = np.array([len(r['boxes']) for r in a.rows])
    ids = np.repeat(np.arange(len(refs)), count)
    shifts, code = voting(refs, a, b, limit, wide_at)
    drop = rules(refs, a.rows, ids, cfg, guard)
    out = csv.writer(sys.stdout, lineterminator='\n')
    out.writerow(HEADER)
    for rep, fold in enumerate(assignments(len(refs))):
        if rep >= args.splits:
            break
        left, local = a.run(fold, count)
        right, wide = b.run(fold, count)
        extras = fine.run(fold, count)
        codes = [code(fold != k) for k in range(5)]
        mask = drop(fold)['v20']
        logits = np.empty(len(y))
        for k in range(5):
            test = fold[index] == k
            train = ~test & valid
            blob = fit(x[train], y[train])
            scale, bias = np.frombuffer(blob,'<f',2,84)
            logits[test] = x[test]@np.frombuffer(blob,'i1',84)*scale+bias
        tiny = proposals[:,4] < size
        raw = proposals[:,5]+margin/100
        low = logits-logit(small/100)
        high = np.where(count[index]>=minimum, logits-logit(large/100), -np.inf)
        options = {
            'v21': np.full(len(y),-np.inf),
            'fixed': np.where(tiny,raw,-np.inf),
            'no-fallback': np.where(tiny,low,high),
            'joint': np.where(tiny,raw+blend/100*np.maximum(0,low-raw),high),
        }
        stats = {k: np.zeros(3+len(PEOPLE)+len(PAIRS), int) for k in options}
        for i, r in enumerate(refs):
            baseline = boxes(r, left[i], wide[i] if count[i] >= wide_at else right[i], cfg, extras[i])
            base = dict(zip(shifts[i], np.flatnonzero(ids == i), strict=True))
            pred, removed = [], set()
            for p in baseline:
                key = tuple(p)
                if key in base:
                    p = adjust(p, shifts[i][key], codes[fold[i]], r)
                    if mask[base[key]]:
                        removed.add(tuple(p))
                pred.append(p)
            append_maxima(r, local[i], pred, cfg)
            for tag, z in options.items():
                kept = [p for p in pred if tuple(p) not in removed]
                added = []
                for j in sorted(np.flatnonzero((index==i)&(z>=0)),key=lambda k:-z[k]):
                    q = [*proposals[j,1:5], .7+z[j]]
                    if all(overlap(q, p)<limit for p in pred+added):
                        added.append(q)
                hit, skip = match_image(r, sorted(kept+added,key=lambda p:-p[4]))
                fp = len(kept)+len(added)-len(hit)-skip
                stats[tag] += [len(hit), fp, fp if not r['gt'] else 0,
                    *[len(hit.intersection(groups[i][g])) for g in PEOPLE],
                    *[sum(j in hit and k in hit for j,k in groups[i][g]) for g in PAIRS]]
        for tag, values in stats.items():
            tp, fp = values[:2]
            out.writerow([tag, rep, *metrics(int(tp), int(fp)), *values])


if __name__ == '__main__':
    main()
