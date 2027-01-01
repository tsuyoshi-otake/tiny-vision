"""Re-score the frozen ordered detections and verify the paired timing tables offline."""
import argparse
import gzip
import json
import tempfile
from pathlib import Path
import numpy as np
from evaluate import HERE, checked, collect, main, load

RESULTS = HERE/'results'
ARCHIVE = RESULTS/'outputs.jsonl.gz'


def freeze(src):
    _, rows = collect(src)
    parts = [(src/'settings.json').read_bytes()]
    parts += [(src/f"{r['id']:012d}.json").read_bytes() for r in rows]
    ARCHIVE.write_bytes(gzip.compress(b''.join(parts), compresslevel=9, mtime=0))


def stats(ledger):
    # Resample whole batches to keep nearby photos and warmups together.
    rng = np.random.default_rng(263)
    def strata(arr):
        a = arr.reshape(-1, 10, 2).sum(axis=1)
        return a[rng.integers(0, len(a), size=(10000, len(a)))].sum(axis=1)
    rows = ledger['rows']
    result = {}
    for field in ['ns', 'cpuUs']:
        samples = np.array([[r[m][field] for m in ['v262', 'candidate']] for r in rows], dtype=np.float64)
        fixed, fresh = strata(samples[:50]), strata(samples[50:])
        result[field] = {}
        for key, arr, sims in [('fixed', samples[:50], fixed), ('fresh', samples[50:], fresh),
                               ('combined', samples, fixed+fresh)]:
            means = arr.mean(axis=0)
            assert len(arr) == ledger['summary'][key]['count']
            for i, name in enumerate(['v262', 'candidate']):
                assert np.isclose(ledger['summary'][key][name]['ms' if field=='ns' else 'cpuMs'],
                                  means[i]/(1e6 if field=='ns' else 1e3), rtol=1e-12)
                if field=='ns' and ledger['threads']==1:
                    group = rows[:50] if key=='fixed' else rows[50:] if key=='fresh' else rows
                    for label, col in [('grids','calls'),('cells','cells')]:
                        assert sum(r[name][col] for r in group) == ledger['summary'][key][name][label]
            pct = 1-sims[:,1]/sims[:,0]
            result[field][key] = dict(reduction=1-means[1]/means[0],
                                       batchBootstrap95=np.quantile(pct, [.025,.975]).tolist())
    return result


def check():
    with tempfile.TemporaryDirectory() as tmp:
        tmp = Path(tmp)
        cfg, *records = gzip.decompress(ARCHIVE.read_bytes()).splitlines()
        assert len(records) == 540
        (tmp/'settings.json').write_bytes(cfg+b'\n')
        for i, record in enumerate(records):
            row = json.loads(record)['row']
            assert row['i'] == i
            (tmp/f"{row['id']:012d}.json").write_bytes(record+b'\n')
        main(tmp, tmp)
        for f in ['summary.json', 'per-image.csv']:
            assert (tmp/f).read_bytes() == (RESULTS/f).read_bytes(), f
        _, signature = checked(tmp/'settings.json', 'settings', 'signature')
        pairs = [json.loads(x)['row'] for x in records if 'v262' in json.loads(x)['row']]
        results = {}
        for t in (1, 8):
            data = load(RESULTS/f'paired-{t}.json')
            assert data['threads'] == t and data['signature'] == signature and data['batch']==10
            assert len(data['rows']) == len(pairs) == 90
            for row, original in zip(data['rows'], pairs, strict=True):
                assert all(row[k] == original[k] for k in ['id', 'i', 'order'])
            results[str(t)] = stats(data)
        return results


if __name__ == '__main__':
    if not __debug__:
        raise SystemExit("Run without -O")
    parser = argparse.ArgumentParser()
    parser.add_argument('--freeze', type=Path)
    parser.add_argument('--intervals', action='store_true')
    args = parser.parse_args()
    if args.freeze:
        freeze(args.freeze)
    else:
        result = check()
        if args.intervals:
            (RESULTS/'intervals.json').write_text(json.dumps(result, indent=2)+'\n')
        else:
            assert result == load(RESULTS/'intervals.json')
        print('540 images, 2 x 90 paired measurements verified')

