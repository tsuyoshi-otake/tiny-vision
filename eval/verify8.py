"""Check the distributed v8 bytes and decoder, then validate available summaries.

Use --weights-only to skip reading any result files. No images are loaded.
"""
from pathlib import Path
import argparse
import hashlib
import json
import subprocess
import sys

import numpy as np

sys.dont_write_bytecode = True
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'train'))
from entropy7 import decode, encode


def require(condition, message):
    if not condition:
        raise AssertionError(message)


def read(name):
    return (ROOT / name).read_bytes()


def verify_package():
    blob = read('release/vision-3k-v8.bin')
    stage, post, mask, car, portrait = (
        read(name + '.bin') for name in (
            'person/stage', 'person/post', 'mask/mask', 'car/car', 'portrait/portrait'
        )
    )
    require(len(post) in (240, 360, 247, 367), 'unexpected v8 post length')
    require((len(mask), len(car), len(portrait)) == (496, 200, 76), 'incorrect tail boundaries')
    require(len(blob) == len(stage) + len(post) + 772 <= 3070, 'wrong total weight size')
    require(stage + post == read('person/detector.bin'), 'detector components differ')
    require(blob == stage + post + mask + car + portrait, 'release and component bytes differ')
    require(blob[-772:] == read('ref/vision-3k-v7.bin')[-772:], 'v7 tail changed')
    require(stage == read('experiments/bodies/selected.bin'), 'stage differs from the selected backbone')
    raw = decode(stage)
    require(len(raw) == 2035 and encode(raw) == stage, 'noncanonical rANS round trip')

    # Recreate build.cjs concatenation without writing any generated files.
    fragments = ('grid', 'simd', 'network', 'compress', 'post', 'patchrank', 'refine', 'rerank', 'vote', 'peer', 'fuse', 'detect')
    detector = b''.join(read('person/' + name + '.js') for name in fragments)
    require(detector == read('person/detector.js'), 'stale detector.js')
    modules = ['mask/mask.js', 'car/car.js', 'portrait/portrait.js', 'track/track.js', 'runtime.js']
    require(b'\n'.join([detector, *map(read, modules)]) == read('release/tiny-vision-3k-v8.js'),
            'stale distribution JS')
    return blob, raw, post


def expand_network(raw):
    # Stored kernels use signed 3-bit weights. Reflection swaps channel groups.
    p = np.frombuffer(raw, 'u1')
    packed = np.unpackbits(p[:1845], bitorder='little').reshape(-1, 3) @ [1, 2, -4]
    affine = np.frombuffer(raw, '<f2', 80, 1845).reshape(5, 8, 2).astype('f')
    arrays = []
    for j, (channels, width) in enumerate([(15, 3), (16, 3), (16, 3), (16, 3), (16, 1)]):
        n = channels * width * 24
        u = packed[:n].reshape(8, channels, 3, width) * affine[j, :, 0, None, None, None]
        packed = packed[n:]
        mirror = ([0, 7, 6, 5, 4, 3, 2, 1, *range(8, 15)] if j == 0
                  else [*range(8, 16), *range(8)])
        weights = np.concatenate([u, u[:, mirror, :, ::-1]]).transpose(2, 3, 1, 0)
        arrays.extend([weights.ravel(), np.tile(affine[j, :, 1], 2)])
    require(not packed.size, 'unused convolution coefficients')
    head = signed4(p[-30:-10]).reshape(5, 8)
    head *= np.exp2((p[-10:-5].astype('f') - 128) / 16)[:, None]
    arrays.extend([np.c_[head, head * np.array([1, -1, 1, 1, 1])[:, None]].ravel(),
                   p[-5:].view('i1').astype('f') / 48])
    return arrays


def signed4(p):
    values = np.stack([p & 15, p >> 4], axis=-1).ravel().astype('f')
    values[values >= 8] -= 16
    return values


def expand_post(post):
    if len(post) % 60 == 7: post = post[:-7]
    # The last 120 bytes are a fixed patch head. Only the MLP length varies.
    p = np.frombuffer(post, 'u1')
    arrays = []
    for start in range(0, len(post) - 120, 60):
        arrays.extend([signed4(p[start:start + 54]),
                       np.frombuffer(post, '<f2', 3, start + 54)])
    arrays.extend([signed4(p[-120:-8]), np.frombuffer(post, '<f2', 3, len(post) - 8),
                   [(int(p[-2]) - 128) / 100, int(p[-1]) / 100]])
    return arrays


def compare_decoders(raw, post):
    # Ask the packaged CommonJS module for its loaded coefficients, including
    # the two calibration bytes. This catches byte-offset errors in either head.
    source = """
const fs=require('node:fs'), T=require('./release/tiny-vision-3k-v8.js')
const bytes=fs.readFileSync('release/vision-3k-v8.bin')
const {net,head,strength}=new T(bytes).person
const arrays=net.conv.flatMap(l=>[l.weights,l.bias])
arrays.push(net.head,net.bias)
for(const u of head.units)arrays.push(u.w,[u.scale,u.bias,u.out])
arrays.push(head.w,[head.scale,head.gain,head.intercept],[head.threshold,strength])
const data=Buffer.alloc(arrays.reduce((n,a)=>n+a.length,0)*4)
let off=0
for(const a of arrays)for(const value of a)off=data.writeFloatLE(value,off)
process.stdout.write(data)
"""
    actual = np.frombuffer(subprocess.check_output(['node', '-e', source], cwd=ROOT), '<f4')
    expected = np.concatenate(expand_network(raw) + expand_post(post))
    require(np.isfinite(expected).all() and np.isfinite(actual).all(), 'non-finite coefficients')
    np.testing.assert_allclose(actual, expected, rtol=1e-6)
    return actual.size


def check_summary(path):
    doc = json.loads(path.read_text())
    if not isinstance(doc, dict) or not isinstance(doc.get('metrics'), dict):
        return
    m = doc['metrics']
    if 'F1' not in m:
        return
    rows = doc['rows']
    require(len(rows) == m['images'] == len({r['key'] for r in rows}), f'{path.name}: duplicate rows')
    for r in rows:
        require(0 <= r['tp'] <= r['n'] and r['fp'] >= 0, f"{path.name}: invalid counts for {r['key']}")
        if 'inter' in r:
            require(0 <= r['inter'] <= r['union'], f'{path.name}: invalid mask counts')
    n, tp, fp = (sum(r[k] for r in rows) for k in ('n', 'tp', 'fp'))
    require((tp, fp, n - tp) == (m['tp'], m['fp'], m['fn']), f'{path.name}: totals')
    ratios = {'precision': (tp, tp + fp), 'recall': (tp, n), 'F1': (2 * tp, tp + fp + n)}
    if 'IoU' in m:
        ratios['IoU'] = (sum(r['inter'] for r in rows), sum(r['union'] for r in rows))
    for key, (num, den) in ratios.items():
        if den:
            np.testing.assert_allclose(m[key], num / den, err_msg=f'{path.name}: {key}')
        else:
            require(m[key] in (None, 0), f'{path.name}: unexpected empty {key}')
    print(path.name, n, tp, fp, n - tp, round(200 * tp / (tp + fp + n or 1), 4))


if __name__ == '__main__':
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('--weights-only', action='store_true', help='skip saved metric summaries')
    args = cli.parse_args()
    blob, raw, post = verify_package()
    count = compare_decoders(raw, post)
    if not args.weights_only:
        for path in sorted((ROOT / 'results').glob('*.json')):
            check_summary(path)
    print('OK v8', len(blob), 'bytes, post', len(post), 'bytes,', count,
          'expanded values', hashlib.sha256(blob).hexdigest())
