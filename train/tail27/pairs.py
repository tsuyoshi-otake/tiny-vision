"""Mine the hardest same-image negatives, using only calibration data."""
import argparse
from pathlib import Path
import hashlib
import json
import struct
import numpy as np
from rank import train, DIM


def mine(groups, scores, y):
    pairs = []
    for group in np.unique(groups):
        rows = np.flatnonzero(groups == group)
        neg = rows[y[rows] == 0]
        hard = neg[np.argsort(-scores[neg], kind='stable')[:3]]
        pairs.extend((i, j) for i in rows[y[rows] == 1] for j in hard)
    return np.asarray(pairs, dtype=int).T


def fit(file, out):
    blocks = [json.loads(line) for line in file.read_text().splitlines()]
    assert len({b['id'] for b in blocks}) == len(blocks)
    groups = np.repeat(np.arange(len(blocks)), [len(b['items']) for b in blocks])
    data = np.concatenate([np.asarray(b['items'], float) for b in blocks])
    y, x = data[:, 0], data[:, 1:]
    assert x.shape[1] == DIM and np.isfinite(data).all()
    weights = np.ones(len(y))
    seed = train(x, y, weights)
    scales = 2.**((np.array(list(seed[52:56]), float)-128)/12)
    logits = x @ (np.frombuffer(seed, 'i1', DIM)*np.repeat(scales, 13)) + struct.unpack('<f', seed[-4:])[0]
    pos, neg = mine(groups, logits, y)
    assert np.all(groups[pos] == groups[neg]) and np.all(y[pos] > y[neg])
    summary = dict(images=len(blocks), candidates=len(y), positives=int(y.sum()),
                   imagesWithPairs=len(set(groups[pos])), pairs=len(pos), sha256={})
    out.mkdir(exist_ok=True, parents=True)
    for name, strength in [('eligible', 0), ('paired', 1), ('strong', 4)]:
        blob = seed if not strength else train(x, y, weights, (pos, neg, strength))
        assert len(blob) == 60
        (out / (name+'.bin')).write_bytes(blob)
        summary['sha256'][name] = hashlib.sha256(blob).hexdigest()
    print(json.dumps(summary, indent=2))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('samples', type=Path)
    parser.add_argument('out', type=Path)
    args = parser.parse_args()
    fit(args.samples, args.out)
