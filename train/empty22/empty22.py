"""Dev11 only. Reuse v21's photo-wise folds and evaluate the zero-box fallback."""
import argparse
import csv
import json
import sys
from pathlib import Path
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]/'guard21'))
from guard21 import (HEADER, PAIRS, PEOPLE, ROOT, TAGS, Rank, adjust, append_maxima,
                     assignments, boxes, label_groups, match_image, metrics,
                     overlap, readsplit, rules, voting)

MARGINS = (0, 10, 20, 30, 40)


def recover(points, pred, m, limit):
    added = []
    for q in sorted(points, key=lambda q: -q[4]):
        z = q[4]+m/100
        if z < 0:
            break
        if all(overlap(q, b) < limit for b in pred+added):
            added.append([*q[:4], .7+z])
    return added


def score(r, g, pred):
    hit, skip = match_image(r, sorted(pred, key=lambda b: -b[4]))
    fp = len(pred)-len(hit)-skip
    return np.array([len(hit), fp, fp if not r['gt'] else 0,
                     *[len(hit.intersection(g[k])) for k in PEOPLE],
                     *[sum(j in hit and h in hit for j, h in g[k]) for k in PAIRS]])


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('--repeat', action='store_true', help='all 21 assignments')
    refs = readsplit('dev')
    args = cli.parse_args()
    model = (ROOT/'release/vision-5k-v20.bin').read_bytes()
    cfg, wide_at, guard = model[4761:4791], model[4845], model[4973:]
    assert len(model) == 4977 and len(refs) == 617 and sum(len(r['gt']) for r in refs) == 1819
    groups = list(map(label_groups, refs))
    limit = cfg[2]/100
    rows = json.loads(Path('empty22.json').read_text())
    assert [r['id'] for r in rows] == [r['id'] for r in refs]
    weak = [r['normalOnly'] for r in rows]
    a = Rank(refs, TAGS[0], cfg, 'max19')
    b = Rank(refs, TAGS[1], cfg, 'wide19')
    fine = Rank(refs, 'fine17', cfg)
    count = np.array([len(r['boxes']) for r in a.rows])
    assert sum(count == 0) == 151 and all(not weak[i] or n == 0 for i, n in enumerate(count))
    ids = np.repeat(np.arange(len(refs)), count)
    shifts, code = voting(refs, a, b, limit, wide_at)
    drop = rules(refs, a.rows, ids, cfg, guard)
    out = csv.writer(sys.stdout, lineterminator='\n')
    out.writerow(HEADER)
    for rep, fold in enumerate(assignments(len(refs))):
        if rep and not args.repeat:
            break
        left, local = a.run(fold, count)
        right, wide = b.run(fold, count)
        extras = fine.run(fold, count)
        codes = [code(fold != k) for k in range(5)]
        mask = drop(fold)['v20']
        stats = {m: np.zeros(3+len(PEOPLE)+len(PAIRS), int) for m in ('v21', *MARGINS)}
        for i, r in enumerate(refs):
            pred = boxes(r, left[i], wide[i] if count[i] >= wide_at else right[i], cfg, extras[i])
            base = dict(zip(shifts[i], np.flatnonzero(ids == i), strict=True))
            removed = set()
            for j, p in enumerate(pred):
                key = tuple(p)
                if key in base:
                    pred[j] = adjust(p, shifts[i][key], codes[fold[i]], r)
                    if mask[base[key]]:
                        removed.add(tuple(pred[j]))
            append_maxima(r, local[i], pred, cfg)
            kept = [p for p in pred if tuple(p) not in removed]
            old = score(r, groups[i], kept)
            stats['v21'] += old
            for m in MARGINS:
                add = recover(weak[i], pred, m, limit)
                stats[m] += score(r, groups[i], kept+add) if add else old
        for m, values in stats.items():
            tp, fp = values[:2]
            if rep == 0 and m == 'v21':
                assert (tp, fp) == (958, 389)
            out.writerow([m, rep, *metrics(int(tp), int(fp)), *values])


if __name__ == '__main__':
    main()
