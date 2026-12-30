"""Compare v19, v20 and guard21 on dev11 only. Run after gen20.cjs.

Refit all three rankers, the size code, and the verifier by photo. Repeated
assignments check sensitivity to folds on the same development photos.
"""
import csv
import json
import sys
from pathlib import Path

import numpy as np
from scipy.special import expit, logit

from aggregate import HEADER, PAIRS, PEOPLE, VARIANTS, metrics

# Reuse the original fits, vote geometry, matching and suppression. The
# original rank replay fixes row index % 5, so the split-aware loops below
# pass the current photo assignment to every fit.
sys.path.insert(0, str(Path(__file__).resolve().parents[1]/'focus15'))
from diagnose import fit as fit_rank, pack, score
from filter20 import verify
from fine17 import fit as fit_fine
from peaks19 import ROOT, TAGS, adjust, append_maxima, boxes, label_groups, match_image, overlap, readsplit, vote


def load(name, refs):
    rows = json.loads(Path(name+'.json').read_text())
    assert [r['id'] for r in rows] == [r['id'] for r in refs]
    ids = np.repeat(np.arange(len(rows)), [len(r['peaks']) for r in rows])
    ext, fmt = ('.f64', '<d') if name == 'fine17' else ('.f', '<f')
    x = np.fromfile(name+ext, fmt).reshape(-1, 153).astype(float)
    assert len(x) == len(ids) and np.isfinite(x).all()
    return rows, x, ids


class Rank:
    def __init__(self, refs, name, cfg, extra=None):
        self.cfg = cfg
        self.rows, self.x, self.ids = load(name, refs)
        self.peaks = np.array([p for r in self.rows for p in r['peaks']])
        self.active = self.peaks[:, 7] < cfg[2]/100
        self.y = np.where(self.active, self.peaks[:, 6], self.peaks[:, 5])
        self.aux = None
        if extra:
            self.aux = load(extra, refs)
            for original, other in zip(self.rows, self.aux[0], strict=True):
                other['boxes'] = original['boxes']
        else:
            self.x = np.c_[self.x[:, :45], np.clip(self.peaks[:, 8]-cfg[6]/100, 0, cfg[7]), ~self.active]

    def run(self, fold, count):
        main = np.empty(len(self.x))
        if self.aux:
            rows, x, ids = self.aux
            aux = np.empty(len(x))
        for k in range(5):
            train = (fold[self.ids] != k) & (self.y != -2)
            test = fold[self.ids] == k
            y = self.y[train] >= 0
            if self.aux:
                blob = pack(*fit_rank(self.x[train], y, ~self.active[train]))
                main[test] = score(self.x[test], blob)
                sel = fold[ids] == k
                aux[sel] = score(x[sel], blob)
            else:
                blob = fit_fine(self.x[train], y.astype(float))
                scale, bias = np.frombuffer(blob, '<f', 2, 46)
                main[test] = self.x[test, :46]@np.frombuffer(blob, 'i1', 46)*scale+bias
        if self.aux:
            for data, values in [(self.rows, main), (rows, aux)]:
                it = iter(values)
                for row in data:
                    row['scores'] = [(None, next(it)) for _ in row['peaks']]
            return self.rows, rows
        main += (self.cfg[28]+self.cfg[29]*self.x[:, 17])/100
        out = [[] for _ in self.rows]
        for j in np.flatnonzero(self.active & (main >= 0) & (count[self.ids] >= self.cfg[26])):
            out[self.ids[j]].append([*self.peaks[j, :4], .7+main[j]])
        return out


def voting(refs, a, b, limit, wide_at):
    # Fit on original A and B as in vote17. At inference, B can have 32 peaks.
    grid = np.arange(65)
    reward = np.zeros((len(refs), len(grid)))
    norm = np.zeros(len(refs))
    count = np.zeros(len(refs))
    shifts = []
    for i, (r, left, right) in enumerate(zip(refs, a.rows, b.rows, strict=True)):
        wide = b.aux[0][i] if len(left['boxes']) >= wide_at else right
        row = {}
        for q in left['boxes']:
            p = tuple(q[k] for k in ('x', 'y', 'w', 'h', 'score'))
            shift = vote(p, (left, right), limit)
            row[p] = vote(p, (left, wide), limit)
            gt = max(left['gt'], key=lambda g: overlap(g, p), default=None)
            if gt is not None and overlap(gt, p) >= .25:
                u = np.array([overlap(adjust(p, shift, c, r), gt) for c in grid])
                reward[i] += expit((u-.5)/.055)
                norm[i] += np.dot(shift, shift)
                count[i] += 1
        shifts.append(row)

    def code(train):
        penalty = 800*norm[train].sum()/count[train].sum()*(grid/128)**2
        return int((reward[train].sum(0)-penalty).argmax())

    return shifts, code


def rules(refs, rows, ids, cfg, guard):
    x = np.fromfile('filter20.f64', '<d').reshape(-1, 135)
    y = np.array([j for r in rows for j in r['labels']])
    assert len(x) == len(ids) == len(y) and np.isfinite(x).all()
    sizes = np.array([[p['h'], p['score']] for r in rows for p in r['boxes']])
    height = np.array([r['height'] for r in refs])[ids]
    large, cutoff, edge, score = guard
    assert edge == 2  # gen20.cjs stores the two 2% edge flags in columns 16 and 17.
    eligible = ((sizes[:, 0] < large/100*height) & (sizes[:, 1] < score/100) &
                (x[:, 16] == 0) & (x[:, 17] == 0))
    # x[0] is the head cue. x[64] and x[72] are B and local A pre-rank scores
    # multiplied by the IoU with the original base detection.
    weak = eligible & (sizes[:, 0] >= 75) & (x[:, 0] < cfg[6]/100) & (x[:, 64]+x[:, 72] < -2)

    def drop(fold):
        z = verify(x, y, fold[ids])
        return {'v19': np.zeros(len(ids), bool), 'v20': eligible & (z < logit(cutoff/100)),
                'mean30': weak & (z < logit(.3)), 'mean35': weak & (z < logit(.35))}

    return drop


def assignments(n):
    yield np.arange(n) % 5
    for seed in [20, 21]:
        rng = np.random.default_rng(seed)
        for _ in range(10):
            yield rng.permutation(n) % 5


def main():
    refs = readsplit('dev')
    model = (ROOT/'release/vision-5k-v20.bin').read_bytes()
    cfg, wide_at, guard = model[4761:4791], model[4845], model[4973:]
    assert len(model) == 4977 and len(refs) == 617 and sum(len(r['gt']) for r in refs) == 1819
    groups = list(map(label_groups, refs))
    a = Rank(refs, TAGS[0], cfg, 'max19')
    b = Rank(refs, TAGS[1], cfg, 'wide19')
    fine = Rank(refs, 'fine17', cfg)
    count = np.array([len(r['boxes']) for r in a.rows])
    ids = np.repeat(np.arange(len(refs)), count)
    shifts, code = voting(refs, a, b, cfg[2]/100, wide_at)
    drop = rules(refs, a.rows, ids, cfg, guard)
    out = csv.writer(sys.stdout, lineterminator='\n')
    out.writerow(HEADER)
    for rep, fold in enumerate(assignments(len(refs))):
        left, local = a.run(fold, count)
        right, wide = b.run(fold, count)
        extras = fine.run(fold, count)
        codes = [code(fold != k) for k in range(5)]
        masks = drop(fold)
        stats = {tag: np.zeros(3+len(PEOPLE)+len(PAIRS), int) for tag in VARIANTS}
        for i, r in enumerate(refs):
            baseline = boxes(r, left[i], wide[i] if count[i] >= wide_at else right[i], cfg, extras[i])
            base = dict(zip(shifts[i], np.flatnonzero(ids == i), strict=True))
            pred, source = [], {}
            for p in baseline:
                key = tuple(p)
                if key in base:
                    p = adjust(p, shifts[i][key], codes[fold[i]], r)
                    source[tuple(p)] = base[key]
                pred.append(p)
            append_maxima(r, local[i], pred, cfg)
            for tag, mask in masks.items():
                kept = [p for p in pred if tuple(p) not in source or not mask[source[tuple(p)]]]
                hit, skip = match_image(r, kept)
                fp = len(kept)-len(hit)-skip
                stats[tag] += [len(hit), fp, fp if not r['gt'] else 0,
                    *[len(hit.intersection(groups[i][g])) for g in PEOPLE],
                    *[sum(j in hit and k in hit for j, k in groups[i][g]) for g in PAIRS]]
        for tag, values in stats.items():
            tp, fp = values[:2]
            if rep == 0 and tag in ('v19', 'v20'):
                assert (tp, fp) == ((958, 395) if tag == 'v19' else (958, 389))
            out.writerow([tag, rep, *metrics(int(tp), int(fp)), *values])


if __name__ == '__main__':
    main()
