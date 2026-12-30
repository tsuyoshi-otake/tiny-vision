"""Diagnose v15 misses on dev11 only, using the work directory from NOTES.md.

Run python -B "$F/diagnose.py" --cap32 > diagnose15.csv. No photo inference.
v15 uses the shipped classifiers on their own fitting set. rank_oof5 refits only
these classifiers, holding out one image fold at a time. Both are development
measurements, including 168 controls in the overall FP and precision counts.

The stage counts refer to people missed by v13. A candidate
covers a person at IoU >= .50. A_only, B_only and both refer to peaks left
after excluding IoU >= .36 with any v13 output. max_tp15/32 count v13 hits
plus a maximum one-to-one assignment of remaining peaks, before scoring and
NMS. The optional 32-cluster trace measures geometry only. Group rows count
people, including the distinct members of pairs, and can overlap.
"""
import argparse
import csv
import json
import subprocess
import sys
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

from focus import ROOT
from calibrate import TAGS, pack
from rank import fit
from raw import readsplit

sys.path.insert(0, str(ROOT / 'eval'))
from head14 import label_groups, match_image, xywh
from pose11 import percent
from report11 import overlap

GROUPS = ('all', 'small', 'near', 'seated', 'standing', 'head_visible', 'top_edge',
          'edge', 'occluded', 'overlap', 'adjacent_people', 'wrists_people', 'w/h>.67')
MODES = ('v15', 'rank_oof5')


def score(x, blob):
    weights = np.frombuffer(blob, 'i1', count=153)
    s, t, bias = np.frombuffer(blob, '<f', count=3, offset=153)
    return x[:, :45] @ weights[:45] * s + x[:, 45:] @ weights[45:] * t + bias


def branch(name, blob, refs, overlap_limit):
    rows = json.loads(Path(name + '.json').read_text())
    for row, ref in zip(rows, refs, strict=True):
        assert row['id'] == ref['id'] and len(row['peaks']) <= 15
        assert [b[:4] for b in row['gt']] == list(map(xywh, ref['gt']))
    x = np.fromfile(name + '.f', '<f').reshape(-1, 153).astype('d')
    peaks = np.array([p for r in rows for p in r['peaks']])
    assert len(x) == len(peaks) and np.isfinite(x).all() and np.isfinite(peaks).all()
    # Use exactly the labels and quantization from calibrate.py. All peaks
    # of one photo must be assigned to the same fold for both classifiers.
    active = peaks[:, 7] < overlap_limit
    y = np.where(active, peaks[:, 6], peaks[:, 5])
    folds = np.repeat(np.arange(len(rows)) % 5, [len(r['peaks']) for r in rows])
    oof = np.empty(len(x))
    for k in range(5):
        train = (folds != k) & (y != -2)
        fitted = pack(*fit(x[train], y[train] >= 0, ~active[train]))
        oof[folds == k] = score(x[folds == k], fitted)
    scores = iter(zip(score(x, blob), oof, strict=True))
    for row in rows:
        row['scores'] = [next(scores) for _ in row['peaks']]
    return rows


def maximum(edges, missed):
    """Each candidate and each missed person may be used at most once."""
    choices, used = defaultdict(list), {}
    for i, targets in enumerate(edges):
        for j in targets:
            if j in missed:
                choices[j].append(i)

    def take(j, seen):
        for i in choices[j]:
            if i not in seen:
                seen.add(i)
                if i not in used or take(used[i], seen):
                    used[i] = j
                    return True
        return False

    return sum(take(j, set()) for j in choices)


def measure(ref, a, b, raw, cfg, mode, totals):
    assert a['boxes'] == b['boxes'] and a['labels'] == b['labels']
    base = [[p[k] for k in ('x', 'y', 'w', 'h', 'score')] for p in a['boxes']]
    original, _ = match_image(ref, base)
    assert original == {j for j in a['labels'] if j >= 0}
    gt = list(map(xywh, ref['gt']))
    miss = set(range(len(gt))) - original
    cutoff, gain, floor, cap = cfg[2]/100, cfg[5]/100, cfg[6]/100, cfg[7]
    covered, active, added = defaultdict(set), [], []
    for tag, branch, bias in [('A', a, cfg[4]/100), ('B', b, cfg[16]/100)]:
        for p, scores in zip(branch['peaks'], branch['scores'], strict=True):
            targets = {j for j in miss if overlap(p, gt[j]) >= .5}
            covered['peaks'].update(targets)
            assert p[7] == max((overlap(p, q) for q in base), default=0)
            if p[7] >= cutoff:
                continue
            covered[tag].update(targets)
            active.append(targets)
            z = scores[mode] + bias
            if z < -gain*cap:
                continue
            covered['eligible'].update(targets)
            if z >= 0:
                covered['plain'].update(targets)
            z += gain * min(cap, max(0, p[8]-floor))
            if z >= 0:
                covered['pass'].update(targets)
                added.append([*p[:4], .7+z])
    chosen = []
    for box in sorted(added, key=lambda p: -p[4]):
        if all(overlap(box, other) < cutoff for other in chosen):
            chosen.append(box)
    boxes = sorted(base + chosen, key=lambda p: -p[4])
    final, ignored = match_image(ref, boxes)
    labels = label_groups(ref)
    for k in ('adjacent', 'wrists'):
        labels[k+'_people'] = {i for pair in labels[k] for i in pair}
    labels['w/h>.67'] = [i for i, g in enumerate(gt) if g[2] > .67*g[3]]
    extra = set().union(*raw.get('extra', []))
    for group in GROUPS:
        people = set(labels[group])
        lost = people & miss
        peaks, left, right = (lost & covered[k] for k in ('peaks', 'A', 'B'))
        old, tp = len(people & original), len(people & final)
        c = totals[group]
        c.update(n=len(people), v13_tp=old, v13_fn=len(lost),
                 raw=len(lost.intersection(raw['raw'])), top350=len(lost.intersection(raw['top350'])),
                 peak15=len(peaks), absent=len(lost-peaks), blocked=len(peaks-left-right),
                 A_only=len(left-right), B_only=len(right-left), both=len(left & right),
                 active15=len(left | right), max_tp15=old+maximum(active, lost))
        if 'extra' in raw:
            c.update(active32=len(lost & extra),
                     max_tp32=old+maximum(raw['extra'], lost))
        c.update(head_eligible=len(lost & covered['eligible']), no_bonus=len(lost & covered['plain']),
                 scored=len(lost & covered['pass']), gain=len(lost & final), loss=len((people & original)-final),
                 tp=tp, fn=len(people)-tp)
        if group == 'all':
            fp = len(boxes)-tp-ignored
            c.update(fp=fp, ignored=ignored, control_fp=fp if not gt else 0)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--cap32', action='store_true', help='also trace up to 32 clusters per branch')
    if not __debug__:
        parser.error('Run without -O to keep validation enabled')
    args = parser.parse_args()
    refs = readsplit('dev')
    model = (ROOT/'release/vision-5k-v15.bin').read_bytes()
    assert len(model) == 4950 and model[:3045] == (ROOT/'release/vision-5k-v13.bin').read_bytes()
    assert model[3045:4230] == Path('net/deltas.bin').read_bytes()
    assert model[4560:4932] == (ROOT/'person/head.bin').read_bytes()
    cfg = model[4932:]
    assert cfg[14] == 15 and cfg[2] == 36
    a, b = [branch(tag, model[i:i+165], refs, cfg[2]/100) for tag, i in zip(TAGS, (4230, 4395), strict=True)]
    inputs = [dict(id=r['id'], width=r['width'], height=r['height'], gt=r['gt'], boxes=p['boxes'])
              for r, p in zip(refs, a, strict=True)]
    cmd = ['node', Path(__file__).with_suffix('.cjs')]
    if args.cap32:
        cmd.append('--cap32')
    raw = json.loads(subprocess.check_output(cmd, input=json.dumps(inputs).encode()))
    writer = None
    for mode, name in enumerate(MODES):
        totals = defaultdict(Counter)
        for sample in zip(refs, a, b, raw, strict=True):
            measure(*sample, cfg, mode, totals)
        for group, row in totals.items():
            assert row['v13_fn'] == sum(row[k] for k in ('absent', 'blocked', 'A_only', 'B_only', 'both'))
            assert row['active15'] == row['peak15'] - row['blocked']
            assert row['max_tp15'] <= row['v13_tp'] + row['active15'] <= row['n']
            assert row['tp'] == row['v13_tp'] + row['gain'] - row['loss']
            row['recall_pct'] = percent(row['tp'], row['n'])
            if group == 'all':
                row['precision_pct'] = percent(row['tp'], row['tp']+row['fp'])
                row['F1_pct'] = percent(2*row['tp'], row['n']+row['tp']+row['fp'])
            if writer is None:
                writer = csv.DictWriter(sys.stdout, ['split', 'rank', 'group', *row], lineterminator='\n')
                writer.writeheader()
            writer.writerow(dict(split='dev11', rank=name, group=group, **row))


if __name__ == '__main__':
    main()
