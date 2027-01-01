"""Offline consistency check for round 7. Run with Python 3 and NumPy.

    python3 -B hl/expand/verify-ledgers.py

Uses only the distributed files. Rebuilds the pooled scores, paired bootstrap
intervals and timing summaries from the image counts and hashed ledgers. No
JPEGs, raw predictions, model execution or network access needed. The raw box
hashes are commitments here. Re-matching boxes needs the original experiment
output and report.py.
"""
import csv
import math
from pathlib import Path
import re
import sys

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
RESULTS = HERE/'results'
PRIOR = HERE.parent/'refine'
sys.path.insert(0, str(HERE))
import report as metrics

MODES = ('v262', 'previous', 'expanded')
STAGES = ('fixed', 'fresh', 'spot')
FLAGS = {'small': 1, 'near': 2, 'seated': 4, 'upright': 8}
BINS = ('distant_fp', 'partial_fp', 'duplicate_fp')
FIELDS = ('tp', 'fp', 'fn', 'ignored', *BINS, *FLAGS)
DIGEST = re.compile('[0-9a-f]{64}')
sha = metrics.digest
load = metrics.load


def same(actual, expected, key):
    """Check all nested keys, including null/zero distinctions."""
    if isinstance(expected, dict):
        assert isinstance(actual, dict) and actual.keys() == expected.keys(), key
        for k, v in expected.items():
            same(actual[k], v, f'{key}.{k}')
    elif isinstance(expected, list):
        assert isinstance(actual, list) and len(actual) == len(expected), key
        for j, v in enumerate(expected):
            same(actual[j], v, f'{key}[{j}]')
    elif isinstance(expected, float):
        assert type(actual) in (float, int) and math.isfinite(expected)
        assert math.isclose(actual, expected, rel_tol=1e-12, abs_tol=1e-12), key
    else:
        assert type(actual) is type(expected) and actual == expected, key


def read_counts(path):
    with path.open(newline='', encoding='utf-8') as f:
        reader = csv.DictReader(f)
        assert len(reader.fieldnames) == len(set(reader.fieldnames))
        for source in reader:
            row = {}
            for key, value in source.items():
                assert key and value is not None, path
                if key in ('split', 'cohortSplit', 'group', 'first'):
                    row[key] = value
                elif '_stats_' in key:
                    if value:
                        number = int(value) if re.fullmatch('-?[0-9]+', value) else float(value)
                        assert math.isfinite(number)
                        row[key] = number
                else:
                    row[key] = int(value)
                    assert row[key] >= 0, (key, value)
            yield row


def check_counts(row, label):
    people = len(label['gt'])
    assert row['id'] == label['id'] and row['people'] == people
    for key, flag in FLAGS.items():
        assert row[key] == sum(bool(b[4] & flag) for b in label['gt'])
    for model in MODES:
        prefix = model+'_'
        tp, fp = row[prefix+'tp'], row[prefix+'fp']
        assert tp + row[prefix+'fn'] == people
        assert fp == sum(row[prefix+k] for k in BINS)
        if not label['ignore']:
            assert row[prefix+'ignored'] == 0
        if not people:
            assert row[prefix+'distant_fp'] == fp
        for key in FLAGS:
            assert max(0, row[key]+tp-people) <= row[prefix+key] <= min(row[key], tp)
    for old in ('v262', 'previous'):
        gained, lost = row['gained_vs_'+old], row['lost_vs_'+old]
        assert gained-lost == row['expanded_tp']-row[old+'_tp']
        assert gained <= min(row['expanded_tp'], row[old+'_fn'])
        assert lost <= min(row[old+'_tp'], row['expanded_fn'])


def check_models(cfg):
    metrics.check_manifest(HERE, 'frozen.sha256', cfg['candidate'])
    metrics.check_manifest(PRIOR, 'parallel.sha256', cfg['previous'])
    assert cfg['previous']['sha256'] == (
        '3f3749ed4990178a7336a8eb853f8a58037b192b167e1943c11f93c7b9b6773d')
    assert 'parallel.cjs' in cfg['previous']['files']
    assert 'expand.cjs' in cfg['candidate']['files']
    for field, path in [('script', HERE/'benchmark.cjs'), ('pool', ROOT/'photo-pool.cjs'),
                        ('js', ROOT/'release/tiny-vision-5k-v26.2.js'),
                        ('weights', ROOT/'release/vision-5k-v26.bin')]:
        assert cfg[field] == sha(path), path
    original = load(ROOT/'results/coco26.2.json')['settings']
    assert cfg['js'] == original['js'][1] and cfg['weights'] == original['weights']


def load_ledger(stage, accuracy):
    path = RESULTS/(stage+'.json')
    assert sha(path) == accuracy['ledgerSHA256'][stage], path
    data = load(path)
    metrics.verify_chain(data)
    cfg = data['settings']
    assert cfg['stage'] == stage and cfg['workers'] == 8 and cfg['affinity'] == '0-7'
    assert cfg['repeats'] == 1 and cfg['batch'] == (50 if stage == 'fixed' else 25)
    assert DIGEST.fullmatch(data['baseline'])
    check_models(cfg)
    if stage != 'fresh':
        assert cfg['fixedPrevious'] == metrics.FIXED_PREVIOUS
        assert cfg['fixedBase'] == metrics.FIXED_BASE
    expected = {'fixed': 500, 'fresh': 200, 'spot': 50}[stage]
    assert len(data['rows']) == expected
    for i, row in enumerate(data['rows']):
        assert set(row['ns']) == set(MODES)
        assert set(row['prediction']) == (set(MODES) if stage == 'fresh' else {'previous', 'expanded'})
        assert all(DIGEST.fullmatch(v) for v in (row['rgba'], row['jpeg'], *row['prediction'].values()))
        assert row['i'] == i
    return data


def verify_main(stage, ledger, counts):
    cfg = ledger['settings']
    assert len(counts) == len(ledger['rows'])
    for i, (sample, record, row) in enumerate(zip(metrics.samples(stage, cfg),
                                                  ledger['rows'], counts, strict=True)):
        split, category, label, jpeg = sample
        assert row['split'] == stage and row['index'] == i
        assert row['cohortSplit'] == record['split'] == split
        assert row['group'] == record['group'] == category
        assert record['id'] == row['id'] and record['jpeg'] == jpeg
        for key, value in metrics.time_fields(record, stage, i).items():
            assert row[key] == value, (stage, i, key)
        check_counts(row, label)
    groups = {stage: counts}
    if stage == 'fresh':
        for name in ('people', 'background'):
            groups[name] = [r for r in counts if r['group'] == name]
    assert ledger['results'].keys() == groups.keys()
    for name, subset in groups.items():
        metrics.check_timing(subset, ledger['results'][name])


def verify_fixed(ledger, counts):
    assert ledger['baseline'] == metrics.FIXED_BASE
    archive = HERE.parent/'large/results/fixed.json'
    assert ledger['settings']['reference'] == sha(archive) == (
        '1b94b6af5a439596e867fcf39e0687ee7eaf3fe0092939095453f6f06c226e9d')
    prior = PRIOR/'results/per-image.csv'
    assert sha(prior) == 'f6cbb8d9ce1948d3346e3e2555b3db6e678fe63641dde566f662e6ada7824fd9'
    previous = [r for r in read_counts(prior) if r['split'] == 'fixed']
    saved = load(archive)
    metrics.verify_chain(saved)
    for k in ('weights', 'js', 'pool', 'affinity'):
        assert ledger['settings'][k] == saved['settings'][k]
    for row, record, old, archived in zip(counts, ledger['rows'], previous, saved['rows'], strict=True):
        assert row['id'] == old['id'] == archived['id']
        assert all(record[k] == archived[k] for k in ('i', 'id', 'split', 'rgba'))
        assert row['v262_ns'] == archived['ns']['v262']
        for new_key, old_key in [('v262', 'v262'), ('previous', 'refined')]:
            for key in FIELDS:
                assert row[new_key+'_'+key] == old[old_key+'_'+key], (row['id'], key)


def verify_spot(spot, fixed, accuracy):
    cfg = spot['settings']
    assert cfg['fixedReport'] == accuracy['ledgerSHA256']['fixed']
    assert cfg['labels']['spot'] == fixed['settings']['labels']['fixed']
    assert set(spot['results']) == {'spot'}
    for k in ('previous', 'candidate', 'fixedBase', 'fixedPrevious', 'manifests'):
        assert cfg[k] == fixed['settings'][k]
    rows = []
    for i, record in enumerate(spot['rows']):
        for key in ('id', 'i', 'split', 'group', 'jpeg', 'rgba', 'prediction'):
            assert record[key] == fixed['rows'][i][key], (i, key)
        rows.append(metrics.time_fields(record, 'spot', i))
    metrics.check_timing(rows, spot['results']['spot'])
    same(accuracy['spotTiming'], metrics.timings(rows), 'spotTiming')


def main():
    if not __debug__:
        sys.exit('Run without Python optimization to enable integrity checks.')
    report = load(RESULTS/'accuracy.json')
    rows = list(read_counts(RESULTS/'per-image.csv'))
    assert len(rows) == len({row['id'] for row in rows}) == 700
    assert set(report['ledgerSHA256']) == set(STAGES)
    data = {stage: load_ledger(stage, report) for stage in STAGES}
    verify_main('fixed', data['fixed'], rows[:500])
    verify_main('fresh', data['fresh'], rows[500:])
    verify_fixed(data['fixed'], rows[:500])
    verify_spot(data['spot'], data['fixed'], report)
    assert report['seed'] == metrics.SEED and report['bootstrapDraws'] == metrics.DRAWS
    expected, strata = metrics.aggregate(rows)
    same(report['strata'], strata, 'strata')
    same(report['results'], expected, 'results')
    assert expected['fixed']['people'] == 1992 and expected['fresh']['people'] == 321
    files = data['fixed']['settings']['candidate']['files']
    size = sum((HERE/name).stat().st_size for name in files)
    print(f'Checked {len(files)} expansion files ({size} bytes), both model manifests, '
          '700 photos and the separate 50-photo live replay.')
    for name, values in expected.items():
        m = values['expanded']
        f1 = 'n/a' if m['f1'] is None else f"{m['f1']:.2%}"
        print(name, values['images'], 'images, expanded', m['tp'], 'TP', m['fp'],
              'FP', m['fn'], 'FN, F1', f1)


if __name__ == '__main__':
    main()
