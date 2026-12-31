"""Try rescuing weak A/B peaks on dev11 after running scene24.py.

Preserve every v24 detection. Vary only the head bonus of previously rejected
peaks, or lower the score floor for comparison. Never read the benchmark set.
"""
import argparse
import csv
import io
import json
import math
from pathlib import Path
from statistics import fmean
import sys

# The saved results can be checked with just the Python standard library.
sys.path.insert(0, str(Path(__file__).resolve().parents[1]/'guard21'))
from aggregate import HEADER as SCENE_HEADER, RESULTS, metrics

VARIANTS = (
    # Tag, extra fraction of the current bonus, flat margin.
    ('v24', 0, 0),
    ('head1.5', .5, 0),
    ('head2', 1, 0),
    ('head3', 2, 0),
    ('margin0.25', 0, .25),
    ('margin0.50', 0, .50),
    ('margin1.00', 0, 1.00),
)
HEADER = [*SCENE_HEADER, 'extra', 'extraPhotos', 'ignoredDelta']


def weak_peaks(ref, left, right, local, cfg):
    """Same geometry and scoring as distance16.boxes and peaks19.append_maxima."""
    limit = cfg[2]/100
    # A, local A and B all use the same primary detection count.
    group = min(1, max(0, math.log1p(len(left['boxes']))-cfg[24]/100))
    for row, offset, penalty in ((left, cfg[4], 0), (right, cfg[16], 0), (local, cfg[4], .40)):
        assert row['id'] == ref['id'] and row['boxes'] == left['boxes']
        for p, (_, z) in zip(row['peaks'], row['scores'], strict=True):
            if p[7] >= limit:
                continue
            near = min(1, max(0, (p[3]/ref['height']-cfg[19]/100)*cfg[20]))
            far = min(1, max(0, (cfg[22]-p[3])/cfg[23]))
            head = min(cfg[7], max(0, p[8]-cfg[6]/100))
            bonus = (cfg[5]+cfg[18]*near)/100*head
            margin = z + offset/100 + cfg[21]/100*group*far + bonus - penalty
            if margin < 0:
                yield p[:4], margin, bonus


def additions(weak, kept, limit, fraction, flat):
    from scene24 import scene

    # Preserve original detections and reject duplicates among recoveries.
    points = [[*box, z+fraction*bonus+flat] for box, z, bonus in weak
              if z+fraction*bonus+flat >= 0]
    return scene.recover(points, kept, 0, limit)


def baseline():
    with (RESULTS/'scene24.csv').open() as f:
        return [r for r in csv.reader(f) if r[0] == 'v24']


def evaluate():
    import numpy as np
    from scene24 import scene

    refs = scene.readsplit('dev')
    assert len(refs) == 617 and sum(len(r['gt']) for r in refs) == 1819
    groups = list(map(scene.label_groups, refs))
    model = (scene.repo/'release/vision-5k-v20.bin').read_bytes()
    cfg, wide_at = model[4761:4791], model[4845]
    a = scene.Rank(refs, scene.TAGS[0], cfg, 'max19')
    b = scene.Rank(refs, scene.TAGS[1], cfg, 'wide19')
    count = np.array([len(r['boxes']) for r in a.rows])
    kept = json.loads(Path('kept24.json').read_text())
    pairs = json.loads(Path('added24.json').read_text())
    runs = zip(scene.assignments(len(refs)), kept, pairs, baseline(), strict=True)
    out = csv.writer(sys.stdout, lineterminator='\n')
    out.writerow(HEADER)
    for rep, (fold, original, extra, expected) in enumerate(runs):
        left, local = a.run(fold, count)
        right, wide = b.run(fold, count)
        assert len(original) == len(extra) == len(refs)
        rows = []
        for i, ref in enumerate(refs):
            prev = original[i]+extra[i]
            other = wide[i] if count[i] >= wide_at else right[i]
            weak = list(weak_peaks(ref, left[i], other, local[i], cfg))
            rows.append((ref, groups[i], prev, weak, scene.score(ref, groups[i], prev)))
        for tag, fraction, flat in VARIANTS:
            n = photos = 0
            scores = []
            for r, g, prev, weak, old in rows:
                add = additions(weak, prev, cfg[2]/100, fraction, flat)
                n += len(add)
                photos += bool(add)
                scores.append(scene.score(r, g, prev+add) if add else old)
            values = np.sum(scores, axis=0)
            row = [tag, rep, *metrics(*map(int, values[:2])), *values]
            if tag == 'v24':
                assert list(map(str, row)) == expected and n == 0, rep
                base = values
            ignored = n - (values[:2]-base[:2]).sum()
            out.writerow([*row, n, photos, ignored])
        sys.stdout.flush()


def check():
    """Check all splits and summarize saved rows without the training photos."""
    data = (RESULTS/'recovery24.csv').read_text()
    it = csv.reader(io.StringIO(data))
    assert next(it) == HEADER
    expected = baseline()
    assert len(expected) == 21
    groups = {tag: [] for tag, _, _ in VARIANTS}
    for rep, ref in enumerate(expected):
        for tag in groups:
            row = next(it)
            assert row[:2] == [tag, str(rep)] and len(row) == len(HEADER)
            v = dict(zip(HEADER[5:], map(int, row[5:]), strict=True))
            tp, fp = v['TP'], v['FP']
            assert metrics(tp, fp) == list(map(float, row[2:5]))
            assert 0 <= tp <= 1819 and 0 <= v['bgFP'] <= fp
            assert 0 <= v['extraPhotos'] <= min(617, v['extra'])
            assert all(0 <= v[name] <= tp for name in HEADER[8:16])
            if tag == 'v24':
                assert row == ref+['0', '0', '0']
            assert v['extra'] == tp+fp-int(ref[5])-int(ref[6])+v['ignoredDelta']
            groups[tag].append(list(map(float, row[2:])))
    assert next(it, None) is None
    out = csv.writer(sys.stdout, lineterminator='\n')
    out.writerow(['variant', *HEADER[2:], 'wins'])
    for tag, rows in groups.items():
        wins = sum(r[0] > b[0] for r, b in zip(rows, groups['v24'], strict=True))
        out.writerow([tag, *(round(fmean(col), 4) for col in zip(*rows)), wins])


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--check', action='store_true')
    if parser.parse_args().check:
        check()
    else:
        evaluate()
