"""Dev11 photo-mode ablation after gen20.cjs, empty22.json and gen22.cjs.

All four rows per split use the same out-of-fold fits. The 21 assignments
measure sensitivity to the split on the same photos, not fresh test sets.
"""
import csv
import json
import sys
from pathlib import Path

import numpy as np
from scipy.special import logit

from fit22 import (HEADER, PAIRS, PEOPLE, TAGS, Rank, adjust, append_maxima,
                   assignments, boxes, fit, label_groups, metrics, readsplit,
                   repo, rules, targets, voting)

sys.path.insert(0, str(repo/'train/empty22'))
from empty22 import recover, score


def small_candidates(proposals, y, count, fold):
    # Train on all valid peer examples as in fit22, then restrict inference.
    index, x = proposals[:, 0].astype(int), proposals[:, 6:]
    logits = np.empty(len(y))
    for k in range(5):
        test = fold[index] == k
        train = ~test & (y >= 0)
        blob = fit(x[train], y[train])
        scale, bias = np.frombuffer(blob, '<f', 2, 84)
        logits[test] = x[test]@np.frombuffer(blob, 'i1', 84)*scale+bias
    mix = np.where((count[index] >= 2) & (proposals[:, 4] < 75),
                   .5*((proposals[:, 5]+.40)+(logits-logit(.35))), -np.inf)
    candidates = [[] for _ in count]
    for j in np.flatnonzero(mix >= 0):
        candidates[index[j]].append([*proposals[j, 1:5], mix[j]])
    return candidates


def main():
    refs = readsplit('dev')
    assert len(refs) == 617 and sum(len(r['gt']) for r in refs) == 1819
    groups = list(map(label_groups, refs))
    model = (repo/'release/vision-5k-v20.bin').read_bytes()
    cfg, wide_at, guard = model[4761:4791], model[4845], model[4973:]
    limit = cfg[2]/100
    a = Rank(refs, TAGS[0], cfg, 'max19')
    b = Rank(refs, TAGS[1], cfg, 'wide19')
    fine = Rank(refs, 'fine17', cfg)
    count = np.array([len(r['boxes']) for r in a.rows])
    ids = np.repeat(np.arange(len(refs)), count)
    shifts, code = voting(refs, a, b, limit, wide_at)
    drop = rules(refs, a.rows, ids, cfg, guard)

    rows = json.loads(Path('empty22.json').read_text())
    assert [r['id'] for r in rows] == [r['id'] for r in refs]
    empty = [r['normalOnly'] for r in rows]
    assert all(not n or not q for n, q in zip(count, empty, strict=True))
    proposals = np.fromfile('peers22.f64', '<d').reshape(-1, 90)
    assert np.isfinite(proposals).all()
    assert Path('peers22.cfg').read_bytes() == bytes([75, 40, 3, 30, 35, 50, 90, 50, 6, 4])
    y = targets(refs, a.rows, proposals)
    assert (len(y), (y >= 0).sum(), (y > 0).sum()) == (2738, 2731, 258)

    out = csv.writer(sys.stdout, lineterminator='\n')
    out.writerow(HEADER)
    for rep, fold in enumerate(assignments(len(refs))):
        left, local = a.run(fold, count)
        right, wide = b.run(fold, count)
        extras = fine.run(fold, count)
        codes = [code(fold != k) for k in range(5)]
        masks = drop(fold)
        small = small_candidates(proposals, y, count, fold)
        stats = {v: np.zeros(3+len(PEOPLE)+len(PAIRS), int)
                 for v in ('v22', 'guard', 'small', 'v23')}
        for i, r in enumerate(refs):
            pred = boxes(r, left[i], wide[i] if count[i] >= wide_at else right[i], cfg, extras[i])
            base = dict(zip(shifts[i], np.flatnonzero(ids == i), strict=True))
            removed, extra = set(), set()
            for j, p in enumerate(pred):
                key = tuple(p)
                if key in base:
                    pred[j] = adjust(p, shifts[i][key], codes[fold[i]], r)
                    if masks['v20'][base[key]]:
                        removed.add(tuple(pred[j]))
                    if masks['mean35'][base[key]]:
                        extra.add(tuple(pred[j]))
            append_maxima(r, local[i], pred, cfg)
            pred.extend(recover(empty[i], pred, 40, limit))
            # Even a base box removed below blocks new proposals. recover()
            # applies greedy NMS against pred and previously added boxes.
            added = recover(small[i], pred, 0, limit)
            kept = [p for p in pred if tuple(p) not in removed]
            strict = [p for p in kept if tuple(p) not in extra]
            base_score = score(r, groups[i], kept)
            strict_score = score(r, groups[i], strict) if extra else base_score
            stats['v22'] += base_score
            stats['guard'] += strict_score
            stats['small'] += score(r, groups[i], kept+added) if added else base_score
            stats['v23'] += score(r, groups[i], strict+added) if added else strict_score
        for tag, values in stats.items():
            tp, fp = values[:2]
            out.writerow([tag, rep, *metrics(int(tp), int(fp)), *values])


if __name__ == '__main__':
    main()
