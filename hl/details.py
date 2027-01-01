"""Re-match predictions independently. Account for size, pose and false alarms."""
import csv
import hashlib
import json
import sys
from pathlib import Path
from dev import iou

here = Path(__file__).resolve().parent
folder, out = map(Path, sys.argv[1:])
out.mkdir(parents=True, exist_ok=True)
fixed = json.loads((here.parent/'results/pose11-boxes.json').read_text())
fresh = json.loads((here/'fresh/labels.json').read_text())
groups = {'small': 1, 'near': 2, 'seated': 4, 'upright': 8}
models = ('v262', 'hl')
rows = []


def match(label, rec):
    unused = set(range(len(label['gt'])))
    g = label['gt']
    fp = ignored = distant = 0
    for b in rec['boxes']:
        box = [b[k] for k in ('x','y','w','h')]
        scores = [iou(box, a) for a in g]
        best, index = max([(scores[i], i) for i in unused]+[(0, -1)])
        if best >= .5:
            unused.remove(index)
        elif any(iou(box, r) >= .5 for r in label['ignore']):
            ignored += 1
        else:
            fp += 1
            distant += max(scores, default=0) < .1
    assert (len(g), len(g)-len(unused), fp, ignored) == tuple(
        rec[k] for k in ('people','tp','fp','ignored'))
    return set(range(len(g)))-unused, distant


def collect(name, labels):
    totals = json.loads((folder/name/'totals.json').read_text())
    assert totals['settings']['executable'] == hashlib.sha256((here/'person').read_bytes()).hexdigest()
    for i, label in enumerate(labels):
        data = json.loads((folder/name/f"{label['id']:012d}.json").read_text())
        assert data['id'] == label['id'] and data['i'] == i
        row = dict(split=data['split'], index=i, id=data['id'], people=len(label['gt']))
        person = {k: {j for j, a in enumerate(label['gt']) if a[4]&mask}
                  for k, mask in groups.items()}
        row.update({k: len(v) for k, v in person.items()})
        hits = {}
        for model in models:
            rec = data[model]
            detected, distant = match(label, rec)
            hits[model] = detected
            for key in ('tp','fp','ignored','ns'):
                row[model+'_'+key] = rec[key]
            row[model+'_distant_fp'] = distant
            for k, v in person.items():
                row[model+'_'+k] = len(v & detected)
        row['both'] = len(hits['v262'] & hits['hl'])
        rows.append(row)
    for model in models:
        for k in ('tp', 'fp', 'ignored'):
            assert sum(r[model+'_'+k] for r in rows[-len(labels):]) == totals['results']['combined'][model][k]
    (out/(name+'.json')).write_text(json.dumps(totals, indent=2)+'\n')


def report(batch):
    def total(k):
        return sum(r[k] for r in batch)
    res = dict(images=len(batch), people=total('people'), both=total('both'))
    for model in models:
        def get(key):
            return total(model+'_'+key)
        tp, fp, fn = get('tp'), get('fp'), res['people']-get('tp')
        res[model] = dict(tp=tp, fp=fp, fn=fn, ignored=get('ignored'), distant_fp=get('distant_fp'),
                          precision=tp/(tp+fp), recall=tp/(tp+fn), f1=2*tp/(2*tp+fp+fn),
                          exclusive=tp-res['both'])
    res['groups'] = {k: dict(people=total(k), **{m:total(m+'_'+k) for m in models}) for k in groups}
    return res


collect('fixed', fixed['val8'] + fixed['check8'])
collect('fresh', fresh)
assert len({r['id'] for r in rows}) == len(rows) == 700
with (out/'per-image.csv').open('w', newline='') as f:
    writer = csv.DictWriter(f, list(rows[0]), lineterminator='\n')
    writer.writeheader()
    writer.writerows(rows)
reports = {k: report(batch) for k, batch in (
    ('fixed', rows[:500]), ('fresh', rows[500:]), ('combined', rows),
    ('original_licenses', rows[500:599]), ('additional_licenses', rows[599:]))}
(out/'errors.json').write_text(json.dumps(reports, indent=2)+'\n')
