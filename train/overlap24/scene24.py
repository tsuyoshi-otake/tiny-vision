"""Recompute v23 out-of-fold detections, then apply the frozen JS recovery rule."""
import csv
import json
from pathlib import Path
import subprocess
import sys

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent/'peers22'))
import scene23 as scene


def predictions(refs):
    model = (scene.repo/'release/vision-5k-v20.bin').read_bytes()
    cfg, wide_at, guard = model[4761:4791], model[4845], model[4973:]
    limit = cfg[2]/100
    a = scene.Rank(refs, scene.TAGS[0], cfg, 'max19')
    b = scene.Rank(refs, scene.TAGS[1], cfg, 'wide19')
    fine = scene.Rank(refs, 'fine17', cfg)
    count = np.array([len(r['boxes']) for r in a.rows])
    ids = np.repeat(np.arange(len(refs)), count)
    shifts, code = scene.voting(refs, a, b, limit, wide_at)
    drop = scene.rules(refs, a.rows, ids, cfg, guard)
    rows = json.loads(Path('empty22.json').read_text())
    assert [r['id'] for r in rows] == [r['id'] for r in refs]
    detail = np.fromfile('peers22.f64', '<f8').reshape(-1, 90)
    labels = scene.targets(refs, a.rows, detail)
    for fold in scene.assignments(len(refs)):
        left, local = a.run(fold, count)
        right, wide = b.run(fold, count)
        extras = fine.run(fold, count)
        codes = [code(fold != k) for k in range(5)]
        masks = drop(fold)
        remove = masks['v20'] | masks['mean35']
        small = scene.small_candidates(detail, labels, count, fold)
        kept = []
        for i, r in enumerate(refs):
            other = wide[i] if count[i] >= wide_at else right[i]
            pred = scene.boxes(r, left[i], other, cfg, extras[i])
            base = dict(zip(shifts[i], np.flatnonzero(ids == i), strict=True))
            cut = set()
            for j, p in enumerate(pred):
                key = tuple(p)
                if key in base:
                    pred[j] = scene.adjust(p, shifts[i][key], codes[fold[i]], r)
                    if remove[base[key]]:
                        cut.add(tuple(pred[j]))
            scene.append_maxima(r, local[i], pred, cfg)
            pred.extend(scene.recover(rows[i]['normalOnly'], pred, 40, limit))
            added = scene.recover(small[i], pred, 0, limit)
            kept.append([p for p in pred if tuple(p) not in cut]+added)
        yield kept


def main():
    refs = scene.readsplit('dev')
    groups = list(map(scene.label_groups, refs))
    runs = list(predictions(refs))
    Path('kept24.json').write_text(json.dumps(runs))
    subprocess.run(['node', HERE/'gen24.cjs', 'dev'], check=True)
    additions = json.loads(Path('added24.json').read_text())
    with (scene.repo/'results/scene23.csv').open() as f:
        expected = [row for row in csv.reader(f) if row[0] == 'v23']
    assert len(expected) == 21
    out = csv.writer(sys.stdout, lineterminator='\n')
    out.writerow(scene.HEADER)
    for rep, (pred, extra, baseline) in enumerate(zip(runs, additions, expected, strict=True)):
        for tag in ('v23', 'v24'):
            values = sum(scene.score(r, g, p+q if tag == 'v24' else p)
                         for r, g, p, q in zip(refs, groups, pred, extra, strict=True))
            row = [tag, rep, *scene.metrics(*map(int, values[:2])), *values]
            if tag == 'v23':
                assert list(map(str, row)) == baseline, rep
            out.writerow(row)


if __name__ == '__main__':
    main()
