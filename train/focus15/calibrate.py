"""Fit the two 153-feature candidate classifiers on dev11, in deployment order."""
import argparse
import json
from pathlib import Path

import numpy as np

import focus  # Resolve the sibling scale14 training modules.
from raw import readsplit
from rank import fit

TAGS = ('d15atss6', 'd15focus2e10')


def pack(w, bias):
    # The first 45 features describe context. The other 108 describe the cluster.
    scales, codes = [], []
    for block in np.split(w, [45]):
        scale = np.float32(max(abs(block).max()/127, 1e-9))
        scales.append(scale)
        codes.append(np.rint(block/scale).astype('i1'))
    return np.concatenate(codes).tobytes() + np.array([*scales, bias], '<f').tobytes()


def calibrate(name, ids):
    rows = json.loads(Path(name+'.json').read_text())
    if [r['id'] for r in rows] != ids:
        raise ValueError('Unexpected development split or image order')
    x = np.fromfile(name+'.f', '<f').reshape(-1, 153).astype('d')
    peaks = np.array([p for r in rows for p in r['peaks']])
    if len(x) != len(peaks) or not np.isfinite(x).all():
        raise ValueError('Invalid feature matrix for '+name)

    # Peaks overlapping the v13 output help learn appearance. Use all people as
    # potential matches for those examples, and only missed people otherwise.
    active = peaks[:, 7] < .36
    y = np.where(active, peaks[:, 6], peaks[:, 5])
    keep = y != -2
    w, b = fit(x[keep], y[keep] >= 0, ~active[keep])
    blob = pack(w, b)
    Path(name+'.bin').write_bytes(blob)
    print(name, 'total', len(x), 'used', keep.sum(), 'positives', (y >= 0).sum(),
          'active', active.sum(), 'active positives', (active & (y >= 0)).sum())
    return blob


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('tags', nargs='*', default=TAGS)
    if tuple(parser.parse_args().tags) != TAGS:
        parser.error('Expected d15atss6 d15focus2e10 in that order')
    ids = [r['id'] for r in readsplit('dev')]
    result = b''.join(calibrate(tag, ids) for tag in TAGS)
    Path('net/rank.bin').write_bytes(result)
