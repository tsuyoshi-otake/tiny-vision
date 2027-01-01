"""python3 -B hl/parity/evaluate.py /tmp/exp263 [DEST]

Recheck every compact compare.cjs record. Only paired timings enter ratios.
Both detectors share the single accuracy result because their ordered boxes
and scores must be identical. CPU time includes all Node process threads.
"""
import csv
import hashlib
import json
import math
from pathlib import Path
import statistics
import sys

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(ROOT))
from hl.hybrid.report import LABELS, baseline_checksum, digest, load, verify
from hl.refine.report import score

FIXED_SHA = 'f671987c3de30104b64eaea0c6bb1697d56a104d8fe78f76200d8a7d4a2cd6ac'
FRESH = HERE.parent/'holdout263'


def checked(path, key, checksum):
    # Hash the stored JS serialization, including its exact float formatting.
    raw = path.read_bytes().rstrip(b'\n')
    doc = json.loads(raw)
    prefix = ('{"'+key+'":').encode()
    suffix = (',"'+checksum+'":"'+doc[checksum]+'"}').encode()
    assert raw.startswith(prefix) and raw.endswith(suffix), path
    payload = raw[len(prefix):-len(suffix)]
    assert hashlib.sha256(payload).hexdigest() == doc[checksum], path
    assert json.loads(payload) == doc[key], path
    return doc[key], doc[checksum]


def collect(out):
    cfg, signature = checked(out/'settings.json', 'settings', 'signature')
    assert cfg['baseline'] == FIXED_SHA and cfg['stride'] == 10
    for filename, sha in cfg['hashes'].items():
        assert digest(ROOT/filename) == sha, filename
    labels = load(LABELS)
    fixed, rows = [], []
    for split in ('val8', 'check8', 'fresh'):
        fresh = split == 'fresh'
        source = FRESH if fresh else ROOT/'corpus'
        gt = load(FRESH/'labels.json') if fresh else labels[split]
        with (source/(split+'.csv')).open(newline='') as f:
            manifest = list(csv.DictReader(f))
        for j, (g, entry) in enumerate(zip(gt, manifest, strict=True)):
            i, image_id = len(rows), g['id']
            r, _ = checked(out/f'{image_id:012d}.json', 'row', 'sha256')
            group = entry['group'] if fresh else 'people'
            assert group == ('background' if fresh and j >= 30 else 'people')
            assert bool(g['gt']) == (group == 'people')
            assert r['signature'] == signature and r['i'] == i and r['split'] == split
            assert r['group'] == group and r['id'] == image_id == int(entry['image_id'])
            assert r['jpeg'] == entry['sha256'] and r['h'] == g['height']
            assert r['w'] == g.get('width', r['w'])
            paired = fresh or i % 10 == 0
            order = ['candidate']
            if paired:
                order = ['candidate', 'v262'] if (j if fresh else i//10) % 2 else ['v262', 'candidate']
            assert r['order'] == order and paired == ('v262' in r)
            boxes = r['candidate']['boxes']
            if paired:
                assert boxes == r['v262']['boxes'], image_id
            if not fresh:
                fixed.append([r[k] for k in ('id','jpeg','rgba','w','h')] + [boxes])
            _, counts = score(g, boxes)
            row = dict(index=i, id=image_id, split=split, group=group, people=len(g['gt']),
                       **counts, paired=int(paired), first=order[0], warmup='+'.join(r['warmup']))
            for m in ('candidate', 'v262'):
                for k in ('ns', 'cpuUs'):
                    value = r[m][k] if m in order else None
                    assert m not in order or (type(value) is int and value >= int(k == 'ns'))
                    row[m+'_'+k] = value
            rows.append(row)
    assert len(rows) == len({r['id'] for r in rows}) == 540
    assert len(fixed) == 500 and baseline_checksum(fixed) == FIXED_SHA
    assert sum(r['paired'] for r in rows) == 90
    return cfg, rows


def timing(rows, model):
    ns = sorted(r[model+'_ns'] for r in rows)
    n = len(ns)
    ms = sum(ns)/1e6
    cpu = sum(r[model+'_cpuUs'] for r in rows)/1000
    return dict(totalMs=ms, meanMs=ms/n, medianMs=statistics.median(ns)/1e6,
                p95Ms=ns[math.ceil(.95*n)-1]/1e6, cpuTotalMs=cpu, cpuMeanMs=cpu/n)


def summary(rows):
    scores = {k: sum(r[k] for r in rows) for k in
              ('people','tp','fp','fn','ignored','distant_fp','partial_fp','duplicate_fp')}
    gt, tp, fp = scores['people'], scores['tp'], scores['fp']
    assert scores['fn'] == gt-tp
    pairs = [r for r in rows if r['paired']]
    a, b = timing(pairs, 'v262'), timing(pairs, 'candidate')
    paired = dict(images=len(pairs), v262=a, candidate=b, speedup=a['totalMs']/b['totalMs'],
                  wallReduction=1-b['totalMs']/a['totalMs'],
                  cpuReduction=1-b['cpuTotalMs']/a['cpuTotalMs'] if a['cpuTotalMs'] else None,
                  fasterPhotos=sum(r['candidate_ns'] < r['v262_ns'] for r in pairs),
                  candidateFirst=sum(r['first']=='candidate' for r in pairs))
    return dict(images=len(rows), **scores, precision=tp/(tp+fp) if tp+fp else None,
                recall=tp/gt if gt else None, f1=2*tp/(gt+tp+fp) if gt else None,
                fpPerImage=fp/len(rows), imagesWithFP=sum(r['fp']>0 for r in rows),
                candidateAll=timing(rows,'candidate'), paired=paired)


def main(out, dest):
    if not __debug__:
        sys.exit('Run without Python optimization to enable integrity checks.')
    settings, rows = collect(out)
    groups = dict(fixed=rows[:500], val8=rows[:200], check8=rows[200:500], fresh=rows[500:],
                  people=rows[500:530], background=rows[530:], combined=rows)
    results = {name: summary(part) for name, part in groups.items()}
    original = load(ROOT/'results/coco26.2.json')['results']
    for key in ('val8', 'check8', 'fixed'):
        verify(results[key], original['combined' if key=='fixed' else key], key)
    assert results['people']['people'] == 86 and results['background']['people'] == 0
    dest.mkdir(parents=True, exist_ok=True)
    with (dest/'per-image.csv').open('w', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    data = dict(settings=settings, identical=len(rows), pairedImages=90,
                reference='v26.2 cached 500 plus live checks at fixed indices 0,10,...,490 and all 40 fresh',
                results=results)
    (dest/'summary.json').write_text(json.dumps(data, indent=2, allow_nan=False)+'\n')
    for k, r in results.items():
        print(k, r['images'], 'F1', r['f1'], 'paired', r['paired'])


if __name__ == '__main__':
    if len(sys.argv) not in (2,3):
        sys.exit('Usage: python3 -B hl/parity/evaluate.py OUT [DEST]')
    main(Path(sys.argv[1]), Path(sys.argv[-1]))
