"""Run python3 -B hl/hybrid/report.py EXP5 OUT after benchmark.sh measure.

Recheck the timing ledgers and detector outputs, then write per-image.csv and
accuracy.json. Times are from the benchmark ledgers, never from baseline.cjs.
Group flags can overlap. Bootstrap draws are paired by image and stratified
by cohort. Aggregate timing mixes archived and live runs only in combined.
"""
import csv
import hashlib
import json
import math
import statistics
import subprocess
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(HERE.parent / 'round2'))
from summarize import GROUPS, LABELS, digest, iou, load, verify

SEED = 20270105
DRAWS = 10000
MODELS = ('v262', 'hybrid')
SIZE = {'fixed': 500, 'fresh': 200, 'unseen': 115}


def encoded(obj):
    return json.dumps(obj, separators=(',', ':'), ensure_ascii=False, allow_nan=False).encode()


def checksum(obj):
    # Ledger settings and rows have only integers, booleans and strings.
    return hashlib.sha256(encoded(obj)).hexdigest()


def baseline_checksum(values):
    # Baseline boxes contain floats. Use the benchmark's own number formatting
    # (e.g. 0.000001 vs 1e-06) before hashing, with no model execution.
    program = ("const value=JSON.parse(require('node:fs').readFileSync(0));"
               "process.stdout.write(require('node:crypto').createHash('sha256')"
               ".update(JSON.stringify(value)).digest('hex'))")
    return subprocess.check_output(['node', '-e', program], input=encoded(values)).decode()


def verify_chain(ledger):
    prev = checksum(ledger['settings'])
    for row in ledger['rows']:
        prev = checksum([prev, row])
    assert prev == ledger['checkpoint'], 'Timing ledger hash mismatch'


def score(label, boxes):
    """Greedy maximum IoU in the original output order, with later GT winning ties."""
    assert isinstance(boxes, list)
    hits = set()
    ignored = fp = distant = 0
    for b in boxes:
        assert b['label'] == 'person' and b['w'] > 0 and b['h'] > 0
        assert all(type(b[k]) in (int, float) and math.isfinite(b[k])
                   for k in ('x', 'y', 'w', 'h', 'score')), label['id']
        rect = (b['x'], b['y'], b['w'], b['h'])
        overlap = [iou(rect, g) for g in label['gt']]
        best, index = max(((v, j) for j, v in enumerate(overlap) if j not in hits),
                          default=(0, -1))
        if best >= .5:
            hits.add(index)
        elif any(iou(rect, g) >= .5 for g in label['ignore']):
            ignored += 1
        else:
            fp += 1
            distant += max(overlap, default=0) < .1
    assert len(hits) + fp + ignored == len(boxes)
    return hits, fp, ignored, distant


def timings(rows):
    n = len(rows)
    result = {'images': n}
    for model in MODELS:
        values = sorted(r[model + '_ns'] for r in rows)
        ms = sum(values) / 1e6
        result[model] = dict(totalMs=ms, meanMs=ms / n,
                             medianMs=statistics.median(values) / 1e6,
                             p95Ms=values[math.ceil(.95 * n) - 1] / 1e6)
    result['speedup'] = result['v262']['totalMs'] / result['hybrid']['totalMs']
    result['fasterPhotos'] = sum(r['hybrid_ns'] < r['v262_ns'] for r in rows)
    live = sum(r['split'] == 'unseen' for r in rows)
    result.update(livePhotos=live, archivedPhotos=n - live)
    return result


def collect(out, name):
    live = name == 'unseen'
    fixed = name == 'fixed'
    source = ROOT / 'corpus' if fixed else HERE.parent / ('holdout5' if live else 'holdout4')
    labels_path = LABELS if fixed else source / 'labels.json'
    labels = load(labels_path)
    ledger = load(out / 'bench' / (name + '.json'))
    verify_chain(ledger)
    cfg = ledger['settings']
    assert cfg['stage'] == name and cfg['labels'][name] == digest(labels_path)
    assert cfg['affinity'] == '0-7' and cfg['workers'] == 8 and cfg['repeats'] == 1
    for field, file in [('script', HERE / 'benchmark.cjs'), ('pool', ROOT / 'photo-pool.cjs'),
                        ('js', ROOT / 'release/tiny-vision-5k-v26.2.js'),
                        ('weights', ROOT / 'release/vision-5k-v26.bin')]:
        assert cfg[field] == digest(file), file
    for file in ('hybrid.cjs', 'propose', 'rank.json', '../pipe.cjs'):
        assert cfg['candidate'][file] == digest(HERE / file), file
    if not live:
        archive = HERE.parent / 'large/results' / (name + '.json')
        assert cfg['reference'] == digest(archive), archive
        saved = load(archive)
        verify_chain(saved)
        assert len(saved['rows']) == SIZE[name]
    items = []
    for split in (('val8', 'check8') if fixed else ('fresh',)):
        manifest = source / (split + '.csv')
        assert cfg['manifests'][split] == digest(manifest), manifest
        group = labels[split] if fixed else labels
        with manifest.open(newline='') as f:
            for entry, g in zip(csv.DictReader(f), group, strict=True):
                assert int(entry['image_id']) == g['id']
                items.append((split, g, entry['sha256']))
    assert len(items) == len(ledger['rows']) == SIZE[name]
    baseline = []
    rows = []
    for i, ((split, label, jpeg), item) in enumerate(zip(items, ledger['rows'], strict=True)):
        image_id = label['id']
        file = f'{image_id:012d}.json'
        base = load(out / name / 'base' / file)
        path = out / name / 'hybrid' / file
        assert digest(path) == item['prediction'], file
        result = load(path)
        assert item['i'] == i and item['split'] == split
        assert result['id'] == item['id'] == base['id'] == image_id
        assert item['jpeg'] == base['jpeg'] == jpeg and item['rgba'] == base['rgba']
        assert base['h'] == label['height'] and base['w'] == label.get('width', base['w'])
        assert 1 <= base['w'] <= 640 and 1 <= base['h'] <= 640
        assert result['ns'] == item['ns']['hybrid']
        assert all(type(item['ns'][m]) is int and item['ns'][m] > 0 for m in MODELS)
        baseline.append([base[k] for k in ('id', 'jpeg', 'rgba', 'w', 'h', 'boxes')])
        if live:
            assert item['order'] == (['hybrid', 'v262'] if i % 2 else ['v262', 'hybrid'])
        else:
            ref = saved['rows'][i]
            assert item['order'] == ['hybrid']
            assert all(ref[k] == item[k] for k in ('id', 'i', 'split', 'rgba'))
            assert item['ns']['v262'] == ref['ns']['v262']
        row = dict(split=name, cohortSplit=split, index=i, id=image_id, people=len(label['gt']),
                   live=int(live), first=item['order'][0], warmup=int(item['warmup']))
        groups = {k: {j for j, g in enumerate(label['gt']) if g[4] & flag}
                  for k, flag in GROUPS.items()}
        row.update({k: len(v) for k, v in groups.items()})
        hits = {}
        for model, record in [('v262', base), ('hybrid', result)]:
            found, fp, ignored, distant = score(label, record['boxes'])
            hits[model] = found
            counts = dict(tp=len(found), fp=fp, fn=row['people']-len(found),
                          ignored=ignored, distant=distant, ns=item['ns'][model])
            counts.update({k: len(found & ids) for k, ids in groups.items()})
            row.update({model + '_' + k: v for k, v in counts.items()})
        row.update(gained=len(hits['hybrid'] - hits['v262']),
                   lost=len(hits['v262'] - hits['hybrid']))
        stats = result['stats']
        assert all(type(x) in (int, float) and math.isfinite(x) for x in stats.values())
        assert 0 <= stats['checked'] <= stats['proposed'] and 0 <= stats['hlNs'] <= result['ns']
        assert 0 <= stats['localScans'] <= stats['scans']
        row.update({'stats_' + k: value for k, value in stats.items()})
        rows.append(row)
    assert baseline_checksum(baseline) == cfg['baseline'], name
    published = ledger['results'][name]
    timing = timings(rows)
    assert published['v262SeparatePass'] == (not live)
    for model in MODELS:
        verify(published[model], timing[model], (name, model))
    verify(published, {k: timing[k] for k in ('images', 'speedup', 'fasterPhotos')}, name)
    return rows


def bootstrap(rows, rng):
    fields = ('people', 'v262_tp', 'v262_fp', 'hybrid_tp', 'hybrid_fp')
    a = np.asarray([[row[key] for key in fields] for row in rows], np.int64)
    n = len(rows)
    return np.vstack([a[rng.integers(n, size=(100, n))].sum(axis=1)
                      for _ in range(DRAWS // 100)])


def summary(rows, draws):
    def total(key):
        return sum(r[key] for r in rows)

    n = len(rows)
    people = total('people')
    report = dict(images=n, people=people)
    for m in MODELS:
        tp, fp = total(m + '_tp'), total(m + '_fp')
        report[m] = dict(tp=tp, fp=fp, fn=people-tp, ignored=total(m + '_ignored'),
                         distant_fp=total(m + '_distant'), precision=tp/(tp+fp or 1),
                         recall=tp/(people or 1), f1=2*tp/(people+tp+fp or 1))
    gt, a, b, c, d = draws.T
    delta = 200 * (c / np.maximum(1, gt+c+d) - a / np.maximum(1, gt+a+b))
    report['vsV262'] = dict(deltaPoints=100 * (report['hybrid']['f1'] - report['v262']['f1']),
                            pairedImageBootstrap95=np.percentile(delta, [2.5, 97.5]).round(4).tolist(),
                            gained=total('gained'), lost=total('lost'))
    report['groups'] = {k: dict(people=total(k), **{m: total(m+'_'+k) for m in MODELS})
                        for k in GROUPS}
    report['timing'] = timings(rows)
    # A scan invokes one shared CNN kernel for all active grid heads.
    totals = {k[6:]: total(k) for k in rows[0] if k.startswith('stats_')}
    report['stats'] = dict(totals=totals, means={k: x/n for k, x in totals.items()},
                           hlCalls=sum(r['stats_hlNs'] > 0 for r in rows),
                           cnnCalls=totals['scans'], localCalls=totals['localScans'],
                           fullFrameCalls=totals['scans'] - totals['localScans'],
                           noProposals=sum(r['stats_proposed'] == 0 for r in rows),
                           noSelected=sum(r['stats_checked'] == 0 for r in rows),
                           meanSelected=totals['checked']/n, hlTotalNs=totals['hlNs'],
                           hlMeanMs=totals['hlNs']/n/1e6)
    return report


def main(out, dest):
    rng = np.random.default_rng(SEED)
    rows, draws, results = [], [], {}
    for name in SIZE:
        part = collect(out, name)
        rows.extend(part)
        draws.append(bootstrap(part, rng))
        results[name] = summary(part, draws[-1])
        if name == 'fresh':
            results['first700'] = summary(rows, sum(draws))
    assert len(rows) == len({r['id'] for r in rows}) == sum(SIZE.values())
    assert all(r.keys() == rows[0].keys() for r in rows)
    results['combined'] = summary(rows, sum(draws))
    dest.mkdir(parents=True, exist_ok=True)
    with (dest / 'per-image.csv').open('w', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    data = dict(seed=SEED, bootstrapDraws=DRAWS, results=results)
    (dest / 'accuracy.json').write_text(json.dumps(data, indent=2, allow_nan=False) + '\n')
    for name, r in results.items():
        print(name, [(m, round(100*r[m]['f1'], 3), r[m]['tp'], r[m]['fp']) for m in MODELS],
              r['vsV262'], 'speedup', round(r['timing']['speedup'], 3), 'stats', r['stats']['totals'])


if __name__ == '__main__':
    if len(sys.argv) != 3:
        sys.exit('Usage: python3 -B hl/hybrid/report.py EXP5 OUT')
    main(Path(sys.argv[1]), Path(sys.argv[2]))
