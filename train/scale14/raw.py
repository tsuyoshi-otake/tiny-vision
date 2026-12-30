"""Mine proposals with the recovered v13 detector. Run raw.py train for v14."""
import argparse
from collections import defaultdict
from hashlib import sha256
import json
import os
from pathlib import Path
import sys

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
SPLITS = {
    'train': ('pose13.json', 'cb656a980d30d68b554d7efb3a047f298f910eec103c16a08dde6b993367bac9'),
    'dev': ('pose11/dev11.json', '759804dab314459b43fd7019d47790f414599347477e3a241b9fda94ad3fc35b'),
}


def readsplit(split):
    """Check image order because the crop generator consumes one shared RNG."""
    name, expected = SPLITS[split]
    rows = json.loads((Path(os.environ['PEOPLE_ROOT']) / name).read_text())
    ids = ','.join(str(r['id']) for r in rows)
    if sha256(ids.encode()).hexdigest() != expected:
        raise ValueError(f'Unexpected image IDs or ordering in {name}')
    return rows


def grids(row):
    stem = Path('grids') / str(row['id'])
    info = json.loads(stem.with_suffix('.json').read_text())
    if (row['width'], row['height']) != (info['w'], info['h']):
        raise ValueError(f'Image dimensions disagree with {stem}')
    v = np.fromfile(stem.with_suffix('.bin'), 'u1')
    start, out = 0, []
    for s, w, h in info['grids']:
        end = start + w*h*15
        if w >= 9 and h >= 15:
            out.append((s, v[start:end].reshape(h, w, 15)))
        start = end
    if start != len(v):
        raise ValueError(f'Unexpected grid file length for {stem}')
    return out


def run(rows, net, dest):
    import torch

    # Concatenate equal-width buckets vertically. Only retain valid receptive
    # fields within each original level, excluding outputs across the joins.
    packs = defaultdict(list)
    for i, row in enumerate(rows):
        for j, (_, v) in enumerate(grids(row)):
            packs[(v.shape[1]+15)//16*16].append((i, j, v))
    items = [[] for _ in rows]
    with torch.inference_mode():
        for width, pack in packs.items():
            a = np.zeros((1, sum(len(v) for _, _, v in pack), width, 15), 'u1')
            y = 0
            for _, _, v in pack:
                a[0, y:y+len(v), :v.shape[1]] = v
                y += len(v)
            z, f = net(torch.from_numpy(a), features=True)
            z, f = z[0].numpy(), f[0].numpy()
            y = 0
            for i, j, v in pack:
                h, w = v.shape[:2]
                scores = z[y:y+h-14, :w-8, 0].ravel()
                ix = np.argpartition(-scores, min(79, len(scores)-1))[:80]
                ix = ix[np.argsort(-scores[ix])]
                iy, cx = np.divmod(ix, w-8)
                # The downstream classifier reads 24 floats per proposal.
                values = np.column_stack((np.full(len(ix), j), cx, iy, z[y+iy, cx], f[y+iy, cx]))
                items[i].append(values.astype('f'))
                y += h
    for row, levels in zip(rows, items):
        if levels:
            z = np.concatenate(levels)
            z = z[np.argsort(-z[:, 3])]
        else:
            z = np.empty((0, 24), 'f')
        np.save(dest / str(row['id']), z)


def scan(split, net, dest):
    dest = Path(dest)
    dest.mkdir(exist_ok=True)
    rows = readsplit(split)
    for i in range(0, len(rows), 16):
        batch = rows[i:i+16]
        if all((dest / f"{r['id']}.npy").exists() for r in batch):
            continue
        run(batch, net, dest)
        if i % 80 == 0:
            print(dest, split, i, 'of', len(rows), flush=True)


def original():
    # packpair recovers quantized convolutions with explicit normalization.
    # Retain that arithmetic when mining negatives for the original branch.
    os.environ.setdefault('THREADS', '2')
    for key in ('T5', 'T7'):
        os.environ.setdefault(key, str(Path.cwd() / 'net'))
    sys.path.insert(0, str(ROOT / 'train'))
    from packpair import recover

    return recover((ROOT / 'release/vision-5k-v13.bin').read_bytes())


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('splits', nargs='+', choices=SPLITS)
    args = parser.parse_args()
    model = original()
    for split in args.splits:
        scan(split, model, 'raw')
