"""Independently audit the frozen predictions, without downloading the photographs."""
import csv
import gzip
import hashlib
import json
import sys
from collections import Counter
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
OUT = REPO / 'results/eval10'
sys.path.insert(0, str(REPO / 'corpus'))
from census10 import ROOT, ANN_SHA, stream, valid


def checked(path, digest):
    data = path.read_bytes()
    assert hashlib.sha256(data).hexdigest() == digest, path
    return data


def iou(a, b):
    x, y, w, h = a[:4]
    u, v, m, n = b[:4]
    intersection = max(0, min(x+w, u+m)-max(x, u)) * max(0, min(y+h, v+n)-max(y, v))
    return intersection / (w*h + m*n - intersection or 1)


def match(boxes, gt, ignore):
    used, labels = set(), {}
    for b in boxes:
        hit, high = None, .5
        for i, g in enumerate(gt):
            overlap = iou(b, g)
            if i not in used and overlap >= high:
                hit, high = i, overlap
        if hit is not None:
            used.add(hit)
            label = 'tp'
        else:
            label = 'ignored' if any(iou(b, g) >= .5 for g in ignore) else 'fp'
        key = tuple(b[:4])
        assert key not in labels
        labels[key] = label
    return used, labels


def read_group(folder, names):
    base = OUT / folder
    report = json.loads((base/'summary.json').read_bytes())
    frozen = json.loads(checked(base/'freeze.json', report['freezeSha256']))
    checked(REPO/'eval/run10.cjs', frozen['evaluator'])
    for tag in ('v9', 'v10'):
        checked(REPO / f'release/vision-3k-{tag}.bin', frozen[tag]['weights'])
        checked(REPO / f'release/tiny-vision-3k-{tag}.js', frozen[tag]['code'])
    raw = checked(base/'predictions.json.gz', report['predictionsSha256'])
    stored = json.loads(gzip.decompress(raw))
    assert stored['freezeSha256'] == report['freezeSha256']
    entries = iter(stored['predictions'])
    for name in names:
        with (REPO/'corpus'/f'{name}.csv').open(encoding='utf8') as f:
            ids = [int(row['image_id']) for row in csv.DictReader(f)]
        assert len(ids) == len(set(ids)) == frozen['sets'][name]
        subset = [next(entries) for _ in ids]
        assert ids == [row['id'] for row in subset]
        yield name, subset, report[name]
    assert next(entries, None) is None


def compare(group, annotations):
    name, rows, expected = group
    boxes = Counter()
    persons = Counter()
    changed = []
    totals = {tag: Counter() for tag in ('v9', 'v10')}
    for row in rows:
        gt, ignore = annotations[row['id']]
        assert bool(gt) == (name != 'bgtest10')
        found = {tag: match(row[tag], gt, ignore) for tag in totals}
        for tag, (hits, labels) in found.items():
            totals[tag].update(labels.values())
            totals[tag].update(n=len(gt), fn=len(gt)-len(hits), all=len(labels),
                               images=1, positive=int(bool(labels)), boxes=len(labels))
        (old, prev), (new, curr) = found.values()
        persons.update(both=len(old & new), gained=len(new-old), lost=len(old-new),
                       missed_by_both=len(gt)-len(old|new))
        transitions = Counter()
        for b in prev.keys() | curr.keys():
            a, c = prev.get(b, 'absent'), curr.get(b, 'absent')
            if a != c:
                transitions[f'{a}_to_{c}'] += 1
        if transitions:
            changed.append(dict(id=row['id'], changes=dict(sorted(transitions.items()))))
        boxes.update(transitions)
    for tag, stats in totals.items():
        target = expected[tag]
        if name == 'bgtest10':
            assert all(stats[k] == v for k, v in target.items())
        else:
            for key in ('n', 'images', 'tp', 'fp', 'fn', 'all', 'ignored'):
                assert stats[key] == target[key], (name, tag, key, stats[key], target[key])
            assert stats['tp'] / (stats['tp'] + stats['fp']) == target['precision']
            assert stats['tp'] / stats['n'] == target['recall']
            assert 2 * stats['tp'] / (stats['n']+stats['tp']+stats['fp']) == target['F1']
    return dict(targets=dict(persons), changes=dict(sorted(boxes.items())), affected=changed)


def audit():
    for line in (OUT/'fixed.sha256').read_text().splitlines():
        digest, key = line.split(maxsplit=1)
        checked(REPO/key, digest)
    groups = [*read_group('primary', ['check10', 'bgtest10']),
              *read_group('supplementary', ['supplement10'])]
    annotations = {r['id']: ([], []) for _, rows, _ in groups for r in rows}
    assert len(annotations) == 735
    source = ROOT/'person.json'
    with source.open('rb') as fp:
        assert hashlib.file_digest(fp, 'sha256').hexdigest() == ANN_SHA
    for a in stream(source, 'annotations'):
        if a['image_id'] in annotations:
            gt, ignore = annotations[a['image_id']]
            target = valid(a) and any(len(poly)>=6 for poly in a['segmentation'])
            (gt if target else ignore).append(a['bbox'])
    return {g[0]:compare(g, annotations) for g in groups}


if __name__ == '__main__':
    if not __debug__:
        raise SystemExit('Run without -O to retain the audit checks.')
    print(json.dumps(audit(), indent=2))
