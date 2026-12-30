"""Account for misses on dev11, using the original v23 photo split (index % 5).

Run after scene23.py in the training directory. The baseline uses scores from
out-of-fold fits. Matching unscored proposals is an oracle geometry check only.
The raw pool is limited to A and B, 60 cells per level and 350 per branch.
"""
from collections import Counter
import csv
from itertools import chain
import json
from pathlib import Path
import sys

import numpy as np

import scene23 as scene
from diagnose import maximum, xywh
from guard21 import match_image

FIELDS = ('present', 'base_gate', 'averaging', 'suppressed', 'cap', 'outside')
GROUPS = ('all', *scene.PEOPLE, *scene.PAIRS)


def first_split(refs, cfg, wide_at, guard):
    """Recreate v23's standard output, retaining the pre-score inputs for each image."""
    a = scene.Rank(refs, scene.TAGS[0], cfg, 'max19')
    b = scene.Rank(refs, scene.TAGS[1], cfg, 'wide19')
    count = np.array([len(r['boxes']) for r in a.rows])
    ids = np.repeat(np.arange(len(refs)), count)
    limit = cfg[2]/100
    shifts, code = scene.voting(refs, a, b, limit, wide_at)
    fold = np.arange(len(refs)) % 5
    codes = [code(fold != k) for k in range(5)]
    masks = scene.rules(refs, a.rows, ids, cfg, guard)(fold)
    remove = masks['v20'] | masks['mean35']
    left, local = a.run(fold, count)
    right, wide = b.run(fold, count)
    fine = scene.Rank(refs, 'fine17', cfg).run(fold, count)
    weak = json.loads(Path('empty22.json').read_text())
    assert [r['id'] for r in weak] == [r['id'] for r in refs]
    detail = np.fromfile('peers22.f64', '<f8').reshape(-1, 90)
    labels = scene.targets(refs, a.rows, detail)
    small = scene.small_candidates(detail, labels, count, fold)
    for i, row in enumerate(refs):
        other = wide[i] if count[i] >= wide_at else right[i]
        pred = scene.boxes(row, left[i], other, cfg, fine[i])
        base = dict(zip(shifts[i], np.flatnonzero(ids == i), strict=True))
        cut = set()
        for j, p in enumerate(pred):
            key = tuple(p)
            if key in base:
                pred[j] = scene.adjust(p, shifts[i][key], codes[fold[i]], row)
                if remove[base[key]]:
                    cut.add(tuple(pred[j]))
        scene.append_maxima(row, local[i], pred, cfg)
        pred.extend(scene.recover(weak[i]['normalOnly'], pred, 40, limit))
        added = scene.recover(small[i], pred, 0, limit)
        kept = [p for p in pred if tuple(p) not in cut] + added
        peaks = (left[i]['peaks'], local[i]['peaks'], other['peaks'])
        yield sorted(kept, key=lambda p: -p[4]), peaks, detail[detail[:, 0] == i, 1:5], len(base)


def decode(name, image, scales, max_width):
    """Decode the score-sorted caches with the limits used by cells() and cluster()."""
    raw = np.load(Path('raw_'+name)/(str(image)+'.npy'))
    assert raw.shape[1] == 24 and np.all(np.diff(raw[:, 3]) <= 0)
    use = np.zeros(len(raw), bool)
    for level in np.unique(raw[:, 0]):
        use[np.flatnonzero(raw[:, 0] == level)[:60]] = True
    level, x, y, z, dx, dy, dw, dh = raw[use][:350, :8].astype(float).T
    s = scales[level.astype(int)]
    h = s*12*np.exp(dh.clip(-1.5, 1.5)/4)
    w = h*.37*np.exp(dw.clip(-1.35, max_width)/2.25)
    return np.c_[s*(x+1.5+dx)-w/2, s*(y+5.5+1.5*dy)-h/2, w, h, z]


def clip(boxes, size):
    left = boxes[:, :2].clip(0)
    return np.c_[left, np.minimum(boxes[:, :2]+boxes[:, 2:4], size)-left]


def iou(a, b):
    # a may be a single row or a column of boxes for broadcasting.
    lo = np.maximum(a[..., :2], b[..., :2])
    hi = np.minimum(a[..., :2]+a[..., 2:4], b[..., :2]+b[..., 2:4])
    common = (hi-lo).clip(0).prod(axis=-1)
    return common / (a[..., 2]*a[..., 3]+b[..., 2]*b[..., 3]-common)


def cluster(cells, cap, local=0):
    """Replay the original order before clipping. State 0 = beyond cap, 1 = suppressed, 2 = seed."""
    left = np.arange(len(cells))
    state = np.zeros(len(cells), int)
    merged = []
    while len(left) and len(merged) < cap:
        seed = cells[left[0]]
        box = seed[:4]
        if not local:
            ov = iou(seed, cells[left])
            keep = ov > .45
            selected = cells[left[keep]]
            weights = np.exp(4*(selected[:, 4]-seed[4]))*ov[keep]**3
            box = (weights @ selected[:, :4])/weights.sum()
        ov = iou(box, cells[left])
        if ov.max() >= .4:
            merged.append(box)
        suppressed = ov[1:] >= (local or .35)
        state[left[1:][suppressed]] = 1
        state[left[0]] = 2
        left = left[1:][~suppressed]
    return state, np.array(merged).reshape(-1, 4)


def classify(row, missed, branches, detail, count, cfg, wide_at):
    """Each missed person contributes to one category in descending priority."""
    shape = (row['width'], row['height'])
    info = json.loads((Path('grids')/(str(row['id'])+'.json')).read_text())
    assert (info['w'], info['h']) == shape
    scales = np.asarray(info['grids'])[:, 0]
    pools = [decode(name, row['id'], scales, cfg[k]/100)
             for name, k in [('atss6', 17), ('focus2e10', 15)]]
    states = [np.zeros(len(pool), int) for pool in pools]
    present, blocked = [detail], []
    passes = [(0, cfg[14], 0), (0, cfg[14], .47), (1, 32 if count >= wide_at else cfg[14], 0)]
    for (j, cap, local), peaks in zip(passes, branches, strict=True):
        state, merged = cluster(pools[j], cap, local)
        states[j] = np.maximum(states[j], state)
        found = clip(merged, shape)
        # No dev11 peak may disappear in the size gate unnoticed.
        assert np.all((found[:, 2] >= cfg[12]) & (found[:, 3] >= cfg[13]))
        saved = np.asarray(peaks, float).reshape(-1, 9)
        assert len(found) == len(saved)
        if not len(found):
            continue
        # The descriptor pass reorders peaks. Check every box against that cache.
        order = np.abs(saved[:, None, :4]-found[None, :, :]).max(2).argmin(1)
        assert len(np.unique(order)) == len(found)
        np.testing.assert_allclose(found[order], saved[:, :4], rtol=0, atol=1e-8)
        eligible = saved[:, 7] < cfg[2]/100
        present.append(saved[eligible, :4])
        blocked.append(saved[~eligible, :4])

    gt = np.array([xywh(p) for p in row['gt']])
    raw = clip(np.vstack(pools), shape)
    state = np.concatenate(states)
    options = [np.vstack(present), np.vstack(blocked or [np.empty((0, 4))]),
               raw[state == 2], raw[state == 1], raw[state == 0]]
    groups, remaining = {}, missed.copy()
    all_edges = []
    for tag, proposals in zip(FIELDS[:-1], options, strict=True):
        matches = iou(proposals[:, None], gt) >= .50
        edges = [set(np.flatnonzero(m)) for m in matches[matches.any(1)]]
        all_edges.extend(edges)
        groups[tag] = remaining.intersection(np.flatnonzero(matches.any(0)))
        remaining -= groups[tag]
        # A shared candidate must not be counted twice in a reachability claim.
        assert maximum(all_edges, missed) == len(missed)-len(remaining)
    groups['outside'] = remaining
    return groups


def main():
    refs = scene.readsplit('dev')
    model = (scene.repo/'release/vision-5k-v20.bin').read_bytes()
    cfg, wide_at, guard = model[4761:4791], model[4845], model[4973:]
    counts = {k: Counter() for k in GROUPS}
    stats = np.zeros(len(scene.HEADER)-5, int)
    for row, (boxes, branches, detail, count) in zip(refs, first_split(refs, cfg, wide_at, guard), strict=True):
        labels = scene.label_groups(row)
        stats += scene.score(row, labels, boxes)
        hit, _ = match_image(row, boxes)
        missed = set(range(len(row['gt']))) - hit
        causes = classify(row, missed, branches, detail, count, cfg, wide_at) if missed else {}
        for name, total in counts.items():
            group = range(len(row['gt'])) if name == 'all' else labels[name]
            if name in scene.PAIRS:
                group = set(chain.from_iterable(group))
            total['people'] += len(group)
            total['detected'] += len(hit.intersection(group))
            members = missed.intersection(group)
            total['misses'] += len(members)
            for field, people in causes.items():
                total[field] += len(members & people)
    with (scene.repo/'results/scene23.csv').open() as f:
        expected = next(r for r in csv.DictReader(f) if r['variant'] == 'v23' and r['split'] == '0')
    assert stats.tolist() == [int(expected[k]) for k in scene.HEADER[5:]]
    writer = csv.writer(sys.stdout, lineterminator='\n')
    columns = ('people', 'detected', 'misses', *FIELDS)
    writer.writerow(['group', *columns])
    for name, total in counts.items():
        assert sum(total[k] for k in FIELDS) == total['misses']
        assert total['people'] == total['detected'] + total['misses']
        writer.writerow([name, *[total[k] for k in columns]])


if __name__ == '__main__':
    main()
