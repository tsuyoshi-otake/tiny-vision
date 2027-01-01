"""Recheck all 540 detections and report only separately measured paired speeds.

python3 -B hl/sprint/report.py /tmp/exp264 [DEST] --backend native --check-threads 1
--timings 1 8 requires both complete timed runs. Omit to discover existing runs.
An empty --timings requests just the 540-photo parity check and accuracy.
"""
import argparse
import csv
import gzip
import hashlib
import json
import math
from pathlib import Path
import statistics
import sys

import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(ROOT))
from hl.hybrid.report import LABELS, digest, load, verify
from hl.refine.report import score

ARCHIVE = '939480fad53e900ce5cb4acfab9d2649e4e20a188d58843f7c51f9fa43679a97'
MODELS = ('v262', 'v263', 'v264')
PARITY = HERE.parent/'parity'
WASM = ['release/tiny-vision-5k-v26.2.js', 'photo-pool.cjs']


def unseal(raw, key='record'):
    doc = json.loads(raw)
    h = doc['sha256']
    payload = raw.rstrip(b'\n').removeprefix(('{"'+key+'":').encode()).removesuffix(
        (',"sha256":"'+h+'"}').encode())
    assert hashlib.sha256(payload).hexdigest() == h
    assert json.loads(payload) == doc[key]
    return doc[key]


def reference():
    archive = PARITY/'results/outputs.jsonl.gz'
    assert digest(archive) == ARCHIVE
    header, *lines = gzip.decompress(archive.read_bytes()).splitlines()
    header = json.loads(header)
    for p, sha in header['settings']['hashes'].items():
        assert digest(ROOT/p) == sha, p
    rows = [unseal(line, 'row') for line in lines]
    assert len(rows) == len({r['id'] for r in rows}) == 540
    for i, row in enumerate(rows):
        assert row['i'] == i and row['signature'] == header['signature']
        assert ('v262' in row) == (i >= 500 or i % 10 == 0)
        if 'v262' in row:
            assert row['candidate']['boxes'] == row['v262']['boxes']
    return rows


def records(args, refs, mode, threads):
    timed = mode == 'time'
    folder = args.source/f'{mode}-{args.backend}-{threads}'
    files = {'v262': [ROOT/p for p in WASM],
             'v263': [PARITY/'tiny-vision-5k-v26.3.js', PARITY/'photo-pool.cjs'],
             'v264': [HERE/'tiny-vision-5k-v26.4.js', HERE/'photo-pool.cjs']}
    hashes = {m: [digest(p) for p in paths] for m, paths in files.items()}
    pins = dict(archive=ARCHIVE, backend=args.backend, threads=threads, mode=mode,
                script=digest(HERE/'bench.cjs'), weights=digest(ROOT/'release/vision-5k-v26.bin'),
                addon=(getattr(args,'archived_addon',None) or digest(HERE/'conv.node'))
                      if args.backend == 'native' else None,
                hashes=hashes, warmup=313762 if timed else None)
    settings = None
    rows = []
    step = 10 if timed else 1
    for j in range(0, len(refs), step):
        order = [MODELS[(k+j//10) % 3] for k in range(3)] if timed else ['v264']
        block = [dict(i=r['i'], id=r['id'], split=r['split'], group=r['group'], order=order)
                 for r in refs[j:j+step]]
        for m in order:
            data = unseal((folder/f'{j}-{m}.json').read_bytes())
            if settings is None:
                settings = data['settings']
                for key, v in pins.items():
                    assert settings[key] == v, key
            assert data['settings'] == settings and data['model'] == m and data['order'] == order
            if timed:
                assert settings['batch'] == 10 and data['affinity'] == settings['affinity']
            for off, (actual, row) in enumerate(zip(data['rows'], block, strict=True)):
                ref = refs[j+off]
                assert all(actual[k] == ref[k] for k in ('id', 'i', 'rgba'))
                assert actual['boxes'] == ref['candidate']['boxes'], ref['id']
                keys = ('ns', 'cpuUs', 'cells', 'calls') if threads == 1 else ('ns', 'cpuUs')
                assert all(type(actual[k]) is int and actual[k] >= 0 for k in keys)
                assert actual['ns'] > 0 and actual['cpuUs'] > 0
                row[m] = {k: actual[k] for k in keys}
        rows.extend(block)
    return settings, rows


def accuracy(refs):
    labels = load(LABELS)
    gt = labels['val8'] + labels['check8'] + load(HERE.parent/'holdout263/labels.json')
    counts = []
    for r, g in zip(refs, gt, strict=True):
        assert r['id'] == g['id']
        _, scores = score(g, r['candidate']['boxes'])
        counts.append(dict(id=r['id'], split=r['split'], group=r['group'], people=len(g['gt']), **scores))
    def totals(rows):
        fields = ('people', 'tp', 'fp', 'fn', 'ignored', 'distant_fp', 'partial_fp', 'duplicate_fp')
        s = {k: sum(r[k] for r in rows) for k in fields}
        n, tp, fp = s['people'], s['tp'], s['fp']
        return dict(images=len(rows), **s, precision=tp/(tp+fp) if tp+fp else None,
                    recall=tp/n if n else None, f1=2*tp/(n+tp+fp) if n else None,
                    fpPerImage=fp/len(rows), imagesWithFP=sum(r['fp']>0 for r in rows))
    groups = dict(val8=counts[:200], check8=counts[200:500], fixed=counts[:500],
                  fresh=counts[500:], people=counts[500:530], background=counts[530:], combined=counts)
    results = {k: totals(v) for k, v in groups.items()}
    old = load(PARITY/'results/summary.json')['results']
    for name, stats in results.items():
        verify(old[name], stats, name)
    return results, counts


def timing(rows, threads):
    def group(part):
        n = len(part)
        stats = dict(images=n)
        for m in MODELS:
            ns = sorted(r[m]['ns'] for r in part)
            cpu = sum(r[m]['cpuUs'] for r in part)
            values = dict(totalMs=sum(ns)/1e6, meanMs=sum(ns)/1e6/n, medianMs=statistics.median(ns)/1e6,
                          p95Ms=ns[math.ceil(.95*n)-1]/1e6, cpuTotalMs=cpu/1e3, cpuMeanMs=cpu/1e3/n)
            if threads == 1:
                values.update({k: sum(r[m][k] for r in part) for k in ('cells', 'calls')})
            stats[m] = values
        for m in MODELS[:2]:
            a, b = stats[m], stats['v264']
            delta = dict(speedup=a['totalMs']/b['totalMs'], wallReduction=1-b['totalMs']/a['totalMs'],
                         cpuReduction=1-b['cpuTotalMs']/a['cpuTotalMs'],
                         fasterPhotos=sum(r['v264']['ns'] < r[m]['ns'] for r in part))
            if threads == 1:
                delta['cellReduction'] = 1-b['cells']/a['cells'] if a['cells'] else None
            stats['vs'+m.upper()] = delta
        return stats
    groups = dict(fixed=rows[:50], fresh=rows[50:], people=rows[50:80],
                  background=rows[80:], combined=rows)
    result = {k: group(v) for k, v in groups.items()}
    # Preserve each timed block and the five fixed / four fresh block counts.
    rng = np.random.default_rng(20270108)
    sampled = []
    for cohort in [rows[:50], rows[50:]]:
        blocks = np.asarray([[[r[m][k] for m in MODELS] for k in ('ns', 'cpuUs')]
                             for r in cohort], np.int64).reshape(-1, 10, 2, 3).sum(axis=1)
        sampled.append(blocks[rng.integers(len(blocks), size=(10000,len(blocks)))].sum(axis=1))
    for name, totals in zip(('fixed','fresh','combined'), (*sampled, sum(sampled)), strict=True):
        for i, m in enumerate(MODELS[:2]):
            ci = np.quantile(1-totals[:,:,2]/totals[:,:,i], [.025,.975], axis=0)
            result[name]['vs'+m.upper()]['wallBlock95'] = ci[:,0].tolist()
            result[name]['vs'+m.upper()]['cpuBlock95'] = ci[:,1].tolist()
    return result


def main(args):
    if not __debug__:
        sys.exit('Run without Python optimization.')
    refs = reference()
    check, verified = records(args, refs, 'check', args.check_threads)
    assert len(verified) == len(refs)
    scores, counts = accuracy(refs)
    data = dict(settings=check, identical=len(verified), results=scores, timing={})
    dest = args.dest or args.source/args.backend
    dest.mkdir(parents=True, exist_ok=True)
    threads = args.timings
    if threads is None:
        threads = [t for t in (1,8) if (args.source/f'time-{args.backend}-{t}').exists()]
    for t in threads:
        cfg, rows = records(args, [r for r in refs if 'v262' in r], 'time', t)
        assert len(rows) == 90
        stats = timing(rows, t)
        data['timing'][str(t)] = stats
        write(dest/f'paired-{t}.json', dict(settings=cfg, rows=rows, results=stats))
        print(t, 'threads', stats['combined'])
    with (dest/'per-image.csv').open('w', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=list(counts[0]))
        writer.writeheader()
        writer.writerows(counts)
    write(dest/'summary.json', data)
    print(len(verified), 'identical. F1', {k: s['f1'] for k,s in scores.items()})


def write(path, data):
    path.write_text(json.dumps(data, indent=2, allow_nan=False)+'\n')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('source', type=Path)
    parser.add_argument('dest', type=Path, nargs='?')
    parser.add_argument('--backend', choices=['native','wasm'], default='native')
    parser.add_argument('--check-threads', type=int, choices=[1,8], default=1)
    parser.add_argument('--timings', nargs='*', type=int, choices=[1,8])
    main(parser.parse_args())
