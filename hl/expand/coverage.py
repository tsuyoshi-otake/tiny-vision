"""Development-only geometry diagnostic, run from the repository root.

python3 -B hl/expand/coverage.py ../trainset --cached /tmp/r7/dev0.bin \
  > hl/expand/results/coverage.json
Use collect.cjs dev 0 1 to regenerate the optional float32 candidate cache.
The oracle can discard any false positives. This does not measure final F1.
"""
import argparse
import hashlib
import json
from pathlib import Path
import subprocess
import sys

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
from dev import iou

# Use exactly the sRGB RGBA decode and native stream protocol of collect.cjs.
# Selection and SHA-256 validation occur before any photos are read.
PROPOSE = r"""
const sharp = require('sharp'), path = require('node:path'), assert = require('node:assert/strict')
const {detector} = require('../pipe.cjs')
async function main() {
  const frames = JSON.parse(require('node:fs').readFileSync(0))
  sharp.cache(false)
  sharp.concurrency(1)
  const engines = [detector('../refine/shards'), detector('./scout')]
  try {
    for (const {id,width,height} of frames) {
      const file = path.join(process.argv[1],'data',String(id).padStart(12,'0')+'.jpg')
      const {data,info} = await sharp(file).toColourspace('srgb').ensureAlpha().raw()
        .toBuffer({resolveWithObject:true})
      assert.equal(info.width,width)
      assert.equal(info.height,height)
      const row = [id]
      for (const proc of engines) {
        const {boxes} = await proc.run(data,width,height)
        row.push(boxes.map(b => [b.x,b.y,b.w,b.h,b.score]))
      }
      console.log(JSON.stringify(row))
    }
    for (const proc of engines) await proc.finish()
  } finally { for (const proc of engines) proc.kill() }
}
main().catch(e => {console.error(e); process.exitCode=1})
"""


def sha(file):
    return hashlib.sha256(file.read_bytes()).hexdigest()


def maximum(boxes, people, threshold):
    edges = [[j for j, gt in enumerate(people) if iou(b, gt) >= threshold] for b in boxes]
    assignment = {}

    def assign(i, seen):
        for j in edges[i]:
            if j not in seen:
                seen.add(j)
                if j not in assignment or assign(assignment[j], seen):
                    assignment[j] = i
                    return True
        return False

    return sum(assign(i, set()) for i in range(len(boxes)))


def summarize(labels, frames):
    count = sum(map(len, frames))
    out = dict(proposals=count, meanProposals=count/len(frames))
    for group in ('all', 'small'):
        groups = [[b for b in g['gt'] if group == 'all' or b[3] < 75] for g in labels]
        people = sum(map(len, groups))
        result = out[group] = dict(people=people)
        for t in (0.5, 0.3):
            tp = sum(maximum(p, gt, t) for p, gt in zip(frames, groups, strict=True))
            result[str(t)] = dict(tp=tp, fn=people-tp, maxRecall=tp/people,
                                  maxF1=2*tp/(people+tp))
    return out


def cached(file, new28):
    data = np.fromfile(file, dtype='<f4').reshape(-1, 210)
    by_index = {i: [] for i in range(0, 1800, 10)}
    for row in data:
        i = int(row[208])
        if i not in by_index or row[208] != i or row[209] != 0:
            raise ValueError('Expected only original, unflipped development frames')
        if not np.isfinite(row[:4]).all() or min(row[2:4]) <= 0:
            raise ValueError('Invalid cached candidate')
        by_index[i].append(row[:4].tolist())
    source = dict(sha256=sha(file), rows=len(data))
    sidecar = file.with_suffix('.json')
    if sidecar.exists():
        meta = json.loads(sidecar.read_bytes())
        source['schedule'] = meta['cfg']
        matches = 0
        for (i, boxes), frame, actual in zip(by_index.items(), meta['meta'], new28, strict=True):
            assert i == frame['i'] and not frame['flip'] and len(boxes) == frame['stats']['candidates']
            original = [[b[k] for k in ('x','y','w','h','score')] for b in frame['hl']]
            matches += original == actual
        source['identicalScoutFrames'] = matches
    return list(by_index.values()), source


def main(root, cache):
    path = root/'labels.json'
    if sha(path) != 'ecd0dadda9a6a22f314706c2ca32345c0b29b3569e0be600bc62a08177231076':
        raise ValueError('Expected the 1,800 training/development labels')
    labels = json.loads(path.read_bytes())[::10]
    assert len(labels) == 180
    inputs = [dict(id=g['id'],width=g['width'],height=g['height']) for g in labels]
    hashes = {p: sha(HERE/p) for p in ('../refine/shards','scout')}
    raw = subprocess.check_output(['node','-e',PROPOSE,str(root.resolve())],
                                  input=json.dumps(inputs).encode(), cwd=HERE)
    assert all(sha(HERE/p) == h for p,h in hashes.items()), 'Executable changed during run'
    rows = [json.loads(line) for line in raw.splitlines()]
    assert [r[0] for r in rows] == [g['id'] for g in labels]
    def eligible(boxes):
        return [b for b in boxes if b[3] >= 23 and b[2] >= 4]
    data = dict(prior20=[eligible(r[1])[:20] for r in rows],
                scout20=[eligible(r[2])[:20] for r in rows],
                scout28=[eligible(r[2])[:28] for r in rows],
                scoutAll=[eligible(r[2]) for r in rows])
    output = dict(images=len(labels), labelsSha256=sha(path), executables=hashes,
                  split='train2017 development, zero-based index % 10 == 0, no flips',
                  criterion='Maximum one-to-one IoU matching per frame; small GT (h < 75) matched independently; zero FP oracle',
                  eligibility='Native candidates h >= 23 and w >= 4, returned order preserved',
                  nativeRawCounts=dict(prior=sum(len(r[1]) for r in rows), scout=sum(len(r[2]) for r in rows)))
    if cache:
        data['cnnAssisted'], output['cache'] = cached(cache, data['scout28'])
    output['results'] = {k: summarize(labels, v) for k, v in data.items()}
    print(json.dumps(output, indent=2))


if __name__ == '__main__':
    args = argparse.ArgumentParser(description=__doc__)
    args.add_argument('trainset', type=Path)
    args.add_argument('--cached', type=Path)
    options = args.parse_args()
    main(options.trainset, options.cached)
