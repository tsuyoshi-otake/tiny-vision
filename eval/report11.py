"""Recheck each box against the fixed annotations and compare paired images."""
import csv
import json
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1] / 'results'
MODELS = ('v8', 'v11', 'v11wide', 'v11plus', 'v11fast', 'v12')


def read(name):
    return json.loads((ROOT / (name + '.json')).read_text())


def overlap(a, b):
    x, y, w, h = a[:4]
    u, v, s, t = b[:4]
    area = max(0, min(x+w, u+s) - max(x, u)) * max(0, min(y+h, v+t) - max(y, v))
    return area / (w*h + s*t - area or 1)


def verify(row, truth, *, boxes_only=False):
    assert row['key'] == truth['key'] and row['n'] == len(truth['gt'])
    if boxes_only:
        assert not {'inter', 'union', 'oracle'}.intersection(row)
    else:
        assert 0 <= row['inter'] <= row['union'] <= truth['width'] * truth['height']
    hits, fp, ignored = set(), 0, 0
    last = float('inf')
    for box in row['boxes']:
        assert box[4] <= last
        last = box[4]
        iou, index = max(((overlap(b, box), i) for i,b in enumerate(truth['gt'])
                          if i not in hits), default=(0, -1))
        if iou >= .5:
            hits.add(index)
        elif any(overlap(b, box) >= .5 for b in truth['ignore']):
            ignored += 1
        else:
            fp += 1
    assert (len(hits), fp, ignored) == (row['tp'], row['fp'], row['ignored'])
    return sum(truth['gt'][i][3] < truth['height']/4 for i in hits)


def metrics(counts):
    tp, fp, n, inter, union = counts.T
    return np.stack([tp/(tp+fp), tp/n, 2*tp/(n+tp+fp), inter/union], axis=-1)*100


def compare(split, images, models, summary, intervals):
    truth = read(split+'-boxes')
    assert len(truth) == len({r['key'] for r in truth}) == images
    small = sum(g[3] < r['height']/4 for r in truth for g in r['gt'])
    sample = np.random.default_rng(9).integers(0, images, size=(5000,images))
    labels = ['precision', 'recall', 'F1', 'IoU']
    baselines = {}
    for name in models:
        result = read(name+'-'+split)
        rows = result['rows']
        hits = sum(verify(r,g) for r,g in zip(rows,truth,strict=True))
        counts = np.array([[r[k] for k in ('tp','fp','n','inter','union')] for r in rows])
        totals = counts.sum(0)
        tp, fp, n = totals[:3]
        values = metrics(totals)
        m = result['metrics']
        assert (images,n,tp,fp,n-tp) == tuple(m[k] for k in ('images','n','tp','fp','fn'))
        np.testing.assert_allclose(values, [m[k]*100 for k in labels])
        summary.writerow([split,name,images,n,tp,fp,n-tp,small,hits,*values.round(4)])
        draws = metrics(counts[sample].sum(1))
        baselines[name] = values, draws
        if name == 'v8':
            continue
        for base in (('v8', 'v11plus') if name == 'v12' else ('v8',)):
            reference, baseline = baselines[base]
            lo, hi = np.percentile(draws-baseline, [2.5,97.5], axis=0)
            for i,label in enumerate(labels):
                diff = [values[i]-reference[i], lo[i], hi[i]]
                intervals.writerow([split,name,base,label,*np.round(diff,4)])


if __name__ == '__main__':
    with (ROOT/'v11-summary.csv').open('w') as a, (ROOT/'v11-intervals.csv').open('w') as b:
        summary, intervals = (csv.writer(f,lineterminator='\n') for f in (a,b))
        summary.writerow('split model images n TP FP FN small small_TP precision recall F1 IoU'.split())
        intervals.writerow('split model reference metric delta_pp p025 p975'.split())
        compare('val8',200,(*MODELS,'yolo11'),summary,intervals)
        compare('check8',300,MODELS,summary,intervals)
    ids = [r['id'] for r in read('v8-bgtest8')['rows']]
    for name in MODELS:
        result = read(name+'-bgtest8')
        rows, m = result['rows'], result['metrics']
        assert len(rows) == m['images'] == 150 and [r['id'] for r in rows] == ids
        assert all(r['count'] == len(r['boxes']) for r in rows)
        assert m['positive'] == sum(bool(r['count']) for r in rows)
        assert m['boxes'] == sum(r['count'] for r in rows)
        print(name, m['positive'], 'positive controls,', m['boxes'], 'boxes')
    print((ROOT/'v11-summary.csv').read_text())
