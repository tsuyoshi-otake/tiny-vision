"""python3 -B hl/expand/report.py EXP7 OUT

Recheck benchmark.cjs ledgers and detector outputs, then save accuracy.json and
per-image.csv. No fitting or inference. Stratify paired image resamples by
val8, check8, people and background. Positive deltas mean expanded minus the
named comparator (a negative deltaFp means fewer false positives). F1 and its
delta are undefined on the background-only set. Spot timings never enter the
700-image accuracy or timing totals.
"""
import csv
import json
import math
from pathlib import Path
import statistics
import sys

import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(ROOT))
from hl.hybrid.report import (GROUPS, LABELS, baseline_checksum, digest,
                              load, verify, verify_chain)
from hl.refine.report import score, interval

SEED = 20270107
DRAWS = 10_000
MODELS = ('v262', 'previous', 'expanded')
COUNTS = {'fixed': 500, 'fresh': 200, 'people': 150, 'background': 50, 'combined': 700}
ORDER = ((0, 1, 2), (1, 2, 0), (2, 0, 1), (2, 1, 0), (1, 0, 2), (0, 2, 1))
FP_BINS = ('distant_fp', 'partial_fp', 'duplicate_fp')
FIXED_BASE = 'f671987c3de30104b64eaea0c6bb1697d56a104d8fe78f76200d8a7d4a2cd6ac'
FIXED_PREVIOUS = '582378d827a28702eeb09e10afff332381798b753f16a06a693537eab4efa5cd'


def score_row(row, label, records):
    row['people'] = len(label['gt'])
    groups = {k: {j for j, g in enumerate(label['gt']) if g[4] & flag}
              for k, flag in GROUPS.items()}
    row.update({k: len(ids) for k, ids in groups.items()})
    hits = {}
    for m in MODELS:
        hits[m], counts = score(label, records[m]['boxes'])
        counts.update({k: len(hits[m] & ids) for k, ids in groups.items()})
        row.update({m + '_' + k: v for k, v in counts.items()})
    for m in ('previous', 'v262'):
        row['gained_vs_' + m] = len(hits['expanded'] - hits[m])
        row['lost_vs_' + m] = len(hits[m] - hits['expanded'])


def timings(rows):
    n = len(rows)
    live = sum(r['live'] for r in rows)
    result = dict(images=n, livePhotos=live, archivedPhotos=n-live)
    for m in MODELS:
        values = sorted(r[m + '_ns'] for r in rows)
        ms = sum(values)/1e6
        result[m] = dict(totalMs=ms, meanMs=ms/n, medianMs=statistics.median(values)/1e6,
                         p95Ms=values[math.ceil(.95*n)-1]/1e6)
    for m, ref, key in (('previous', 'v262', 'previousVsV262'), ('expanded', 'v262', 'expandedVsV262'),
                        ('expanded', 'previous', 'expandedVsPrevious')):
        result[key] = result[ref]['totalMs']/result[m]['totalMs']
    for ref in ('v262', 'previous'):
        result['fasterThan'+ref.capitalize()] = sum(r['expanded_ns'] < r[ref+'_ns'] for r in rows)
    return result


def check_timing(rows, published):
    actual = timings(rows)
    assert published['v262SeparatePass'] == (not actual['livePhotos'])
    for m in MODELS:
        verify(published[m], actual[m], m)
    verify(published, {k: v for k, v in actual.items()
                       if k not in (*MODELS, 'archivedPhotos', 'livePhotos')}, 'timing')


def time_fields(item, name, i):
    live = name != 'fixed'
    sequence = ([MODELS[k] for k in ORDER[i % 6]] if live
                else ['expanded', 'previous'] if i % 2 else ['previous', 'expanded'])
    assert item['i'] == i and item['order'] == sequence, (name, i)
    assert all(type(item['ns'][m]) is int and item['ns'][m] > 0 for m in MODELS)
    assert type(item['warmup']) is bool and (i != 0 or item['warmup'])
    return dict(live=int(live), first=sequence[0], warmup=int(item['warmup']),
                **{m+'_ns': item['ns'][m] for m in MODELS})


def check_manifest(folder, filename, record):
    manifest = folder/'results'/filename
    assert digest(manifest) == record['sha256'], manifest
    files = {}
    for line in manifest.read_text().splitlines():
        expected, key = line.split()
        assert key not in files and digest(folder/key) == expected, key
        files[key] = expected
    assert files == record['files'] and files, folder


def ledger(out, name):
    data = load(out/'bench'/(name+'.json'))
    verify_chain(data)
    cfg = data['settings']
    assert cfg['stage'] == name and cfg['affinity'] == '0-7'
    assert cfg['workers'] == 8 and cfg['repeats'] == 1
    for k, file in [('script', HERE/'benchmark.cjs'), ('pool', ROOT/'photo-pool.cjs'),
                    ('js', ROOT/'release/tiny-vision-5k-v26.2.js'),
                    ('weights', ROOT/'release/vision-5k-v26.bin')]:
        assert cfg[k] == digest(file), file
    check_manifest(HERE, 'frozen.sha256', cfg['candidate'])
    check_manifest(HERE.parent/'refine', 'parallel.sha256', cfg['previous'])
    assert 'expand.cjs' in cfg['candidate']['files']
    assert 'parallel.cjs' in cfg['previous']['files']
    if name != 'fresh':
        assert cfg['fixedPrevious'] == FIXED_PREVIOUS and cfg['fixedBase'] == FIXED_BASE
    return data


def samples(name, cfg):
    fixed = name == 'fixed'
    source = ROOT/'corpus' if fixed else HERE.parent/'holdout7'
    labels_path = LABELS if fixed else source/'labels.json'
    assert cfg['labels'][name] == digest(labels_path)
    labels = load(labels_path)
    for split in (('val8', 'check8') if fixed else ('fresh',)):
        manifest = source/(split+'.csv')
        assert cfg['manifests'][split] == digest(manifest)
        group = labels[split] if fixed else labels
        with manifest.open(newline='') as f:
            for j, (entry, g) in enumerate(zip(csv.DictReader(f), group, strict=True)):
                assert int(entry['image_id']) == g['id']
                category = 'people' if fixed else entry['group']
                assert category == ('people' if fixed or j < 150 else 'background')
                assert bool(g['gt']) == (category == 'people')
                if category == 'background':
                    assert not g['ignore']
                yield split, category, g, entry['sha256']


def collect(out, name):
    fixed = name == 'fixed'
    data = ledger(out, name)
    cfg = data['settings']
    assert len(data['rows']) == COUNTS[name]
    if fixed:
        archive = HERE.parent/'large/results/fixed.json'
        assert cfg['reference'] == digest(archive) == (
            '1b94b6af5a439596e867fcf39e0687ee7eaf3fe0092939095453f6f06c226e9d')
        saved = load(archive)
        verify_chain(saved)
        assert len(saved['rows']) == 500
        assert saved['settings']['labels'] == cfg['labels']['fixed']
        for k in ('pool', 'weights', 'js', 'affinity'):
            assert saved['settings'][k] == cfg[k]
    rows, baseline, previous = [], [], []
    for i, (sample, item) in enumerate(zip(samples(name, cfg), data['rows'], strict=True)):
        split, category, g, jpeg = sample
        image_id = g['id']
        file = f'{image_id:012d}.json'
        base = load(out/name/'base'/file)
        assert item['split'] == split and item['group'] == category
        assert item['id'] == base['id'] == image_id
        assert item['jpeg'] == base['jpeg'] == jpeg and item['rgba'] == base['rgba']
        assert base['h'] == g['height'] and base['w'] == g.get('width', base['w'])
        assert 1 <= base['w'] <= 640 and 1 <= base['h'] <= 640
        baseline.append([base[k] for k in ('id', 'jpeg', 'rgba', 'w', 'h', 'boxes')])
        if fixed:
            ref = saved['rows'][i]
            assert all(ref[k] == item[k] for k in ('id', 'i', 'split', 'rgba'))
            assert item['ns']['v262'] == ref['ns']['v262']
        row = dict(split=name, cohortSplit=split, group=category, index=i, id=image_id,
                   **time_fields(item, name, i))
        records = {'v262': base}
        for m in ('previous', 'expanded'):
            path = out/name/m/file
            assert digest(path) == item['prediction'][m], path
            pred = records[m] = load(path)
            assert pred['id'] == image_id and pred['ns'] == item['ns'][m]
            for key, value in pred['stats'].items():
                assert type(value) in (int, float) and math.isfinite(value)
                row[m+'_stats_'+key] = value
        if fixed:
            old = load(out/name/'round6'/file)
            assert old['id'] == image_id and old['boxes'] == records['previous']['boxes'], file
            previous.append([image_id, base['rgba'], records['previous']['boxes']])
        else:
            assert digest(out/name/'base'/file) == item['prediction']['v262'], file
            assert base['ns'] == item['ns']['v262']
        score_row(row, g, records)
        rows.append(row)
    assert baseline_checksum(baseline) == data['baseline']
    if fixed:
        assert data['baseline'] == FIXED_BASE
        assert baseline_checksum(previous) == FIXED_PREVIOUS
    check_timing(rows, data['results'][name])
    if not fixed:
        for group in ('people', 'background'):
            check_timing([r for r in rows if r['group'] == group], data['results'][group])
    return rows, data


def spot_timing(out, full):
    # This independent replay has new ns values, but pins the original files.
    spot = ledger(out, 'spot')
    cfg = spot['settings']
    assert cfg['fixedReport'] == digest(out/'bench/fixed.json')
    assert cfg['labels']['spot'] == full['settings']['labels']['fixed']
    for key in ('candidate', 'previous', 'fixedBase', 'fixedPrevious', 'manifests'):
        assert cfg[key] == full['settings'][key]
    assert len(spot['rows']) == 50
    rows = []
    for i, r in enumerate(spot['rows']):
        original = full['rows'][i]
        for k in ('i', 'id', 'split', 'group', 'jpeg', 'rgba', 'prediction'):
            assert r[k] == original[k], (k, i)
        rows.append(time_fields(r, 'spot', i))
    bases = []
    for row in spot['rows']:
        base = load(out/'fixed'/'base'/f"{row['id']:012d}.json")
        bases.append([base[k] for k in ('id', 'jpeg', 'rgba', 'w', 'h', 'boxes')])
    assert baseline_checksum(bases) == spot['baseline']
    check_timing(rows, spot['results']['spot'])
    return timings(rows)


def bootstrap(rows, rng):
    """One shared image-index draw for every count, including all models."""
    fields = ['people'] + [m+'_'+k for m in MODELS for k in ('tp', 'fp')]
    a = np.asarray([[r[k] for k in fields] for r in rows], dtype=np.int64)
    n = len(rows)
    counts = np.empty((DRAWS, len(fields)), dtype=np.int64)
    for start in range(0, DRAWS, 100):
        batch = counts[start:start+100]
        batch[:] = a[rng.integers(n, size=(len(batch), n))].sum(axis=1)
    return counts


def comparison(rows, report, draws, comparator):
    """Micro deltas, percentage points for F1 and counts for TP and FP."""
    new, old = report['expanded'], report[comparator]
    offset = 1 + MODELS.index(comparator)*2
    tp, fp = draws[:, -2:].T
    prior_tp, prior_fp = draws[:, offset:offset+2].T
    delta = bounds = None
    if report['people']:
        people = draws[:, 0]
        assert np.all(people > 0)
        delta = 100*(new['f1'] - old['f1'])
        bounds = interval(200*(tp/(people+tp+fp) - prior_tp/(people+prior_tp+prior_fp)))
    gained = sum(r['gained_vs_'+comparator] for r in rows)
    lost = sum(r['lost_vs_'+comparator] for r in rows)
    assert gained-lost == new['tp'] - old['tp']
    return dict(deltaPoints=delta, pairedImageBootstrap95=bounds,
                deltaTp=new['tp']-old['tp'], deltaTp95=interval(tp-prior_tp),
                deltaFp=new['fp']-old['fp'], deltaFp95=interval(fp-prior_fp),
                gained=gained, lost=lost)


def summary(rows, draws):
    def total(k):
        return sum(r[k] for r in rows)
    n, people = len(rows), total('people')
    result = dict(images=n, people=people)
    for m in MODELS:
        k = m+'_'
        counts = {key: total(k+key) for key in ('tp', 'fp', 'fn', 'ignored', *FP_BINS)}
        tp, fp = counts['tp'], counts['fp']
        assert counts['fn'] + tp == people
        assert sum(counts[b] for b in FP_BINS) == fp
        result[m] = dict(**counts, fpPerImage=fp/n, imagesWithFP=sum(r[k+'fp'] > 0 for r in rows),
                         precision=tp/(tp+fp) if tp+fp else None,
                         recall=tp/people if people else None,
                         f1=2*tp/(people+tp+fp) if people else None)
    for ref in ('previous', 'v262'):
        result['vs'+ref.capitalize()] = comparison(rows, result, draws, ref)
    result['groups'] = {k: dict(people=total(k), **{m: total(m+'_'+k) for m in MODELS})
                        for k in GROUPS}
    result['timing'] = timings(rows)
    result['stats'] = {}
    for model in ('previous', 'expanded'):
        prefix = model + '_stats_'
        keys = sorted({k for r in rows for k in r if k.startswith(prefix)})
        fields = {}
        for k in keys:
            values = [r[k] for r in rows if k in r]
            fields[k[len(prefix):]] = dict(samples=len(values), total=sum(values),
                                          mean=sum(values)/len(values))
        result['stats'][model] = fields
    return result


def aggregate(rows):
    rng = np.random.default_rng(SEED)
    groups = {}
    for r in rows:
        name = r['cohortSplit'] if r['split'] == 'fixed' else r['group']
        groups.setdefault(name, []).append(r)
    strata = dict(val8=200, check8=300, people=150, background=50)
    assert {k: len(v) for k, v in groups.items()} == strata
    draws = {k: bootstrap(groups[k], rng) for k in strata}
    subsets = dict(fixed=['val8', 'check8'], fresh=['people', 'background'],
                   people=['people'], background=['background'], combined=list(strata))
    results = {}
    for name, keys in subsets.items():
        cohort = [r for k in keys for r in groups[k]]
        assert len(cohort) == COUNTS[name]
        results[name] = summary(cohort, sum(draws[k] for k in keys))
    return results, strata


def main(out, dest):
    if not __debug__:
        sys.exit('Run without Python optimization to enable all integrity checks.')
    fixed, fixed_ledger = collect(out, 'fixed')
    fresh, _ = collect(out, 'fresh')
    spot = spot_timing(out, fixed_ledger)
    rows = fixed + fresh
    assert len(rows) == len({r['id'] for r in rows}) == 700
    assert [sum(r['people'] for r in part) for part in (fixed, fresh)] == [1992, 321]
    results, strata = aggregate(rows)
    published = load(ROOT/'results/coco26.2.json')['results']
    for split in ('check8', 'val8', 'combined'):
        batch = fixed if split == 'combined' else [r for r in fixed if r['cohortSplit'] == split]
        people = sum(r['people'] for r in batch)
        counts = {k: sum(r['v262_'+k] for r in batch) for k in ('tp', 'fp', 'fn', 'ignored')}
        verify(dict(images=len(batch), people=people, **counts,
                    f1=2*counts['tp']/(people+counts['tp']+counts['fp'])),
               published[split], split)
    prior = load(HERE.parent/'refine/results/accuracy.json')['results']['fixed']['refined']
    for key in ('tp', 'fp', 'fn', 'ignored', 'distant_fp', 'partial_fp', 'duplicate_fp', 'f1'):
        assert results['fixed']['previous'][key] == prior[key], key
    data = dict(seed=SEED, bootstrapDraws=DRAWS, strata=strata,
                bootstrap='Paired image percentile intervals, expanded minus comparator. '
                          'F1 differences in percentage points, TP and FP differences in counts.',
                fpBins=dict(distant_fp='IoU < 0.1', partial_fp='0.1 <= IoU < 0.5',
                            duplicate_fp='IoU >= 0.5 with an already matched GT'),
                ledgerSHA256={k: digest(out/'bench'/(k+'.json')) for k in ('fixed', 'fresh', 'spot')},
                results=results, spotTiming=spot)
    text = json.dumps(data, indent=2, allow_nan=False)+'\n'
    dest.mkdir(parents=True, exist_ok=True)
    with (dest/'per-image.csv').open('w', newline='') as f:
        fields = dict.fromkeys(k for r in rows for k in r)
        writer = csv.DictWriter(f, fieldnames=list(fields))
        writer.writeheader()
        writer.writerows(rows)
    (dest/'accuracy.json').write_text(text)
    for name, report in results.items():
        print(name, [(m, report[m]['f1'], report[m]['tp'], report[m]['fp']) for m in MODELS],
              report['vsPrevious'], report['vsV262'])


if __name__ == '__main__':
    if len(sys.argv) != 3:
        sys.exit('Usage: python3 -B hl/expand/report.py EXP7 OUT')
    main(Path(sys.argv[1]), Path(sys.argv[2]))
