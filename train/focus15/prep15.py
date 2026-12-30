"""Reuse the v14 ATSS window sampler on the 1,120 additional photos."""
from contextlib import chdir
from pathlib import Path

import numpy as np

from focus import photos
from prep import prepare
from raw import grids


def build():
    rows = photos()
    dest = Path('more')
    dest.mkdir(exist_ok=True)
    rng = np.random.default_rng(15139)
    windows = assigned = targets = positives = 0
    with (dest / 'inputs').open('wb') as inputs, (dest / 'atss').open('wb') as atss, chdir('extra'):
        for i, row in enumerate(rows):
            raw = np.load(Path('raw') / f"{row['id']}.npy")
            x, _, _, y, matched, total, cells = prepare(row, grids(row), raw, rng)
            x.tofile(inputs)
            y.tofile(atss)
            windows += len(y)
            assigned += matched
            targets += total
            positives += cells
            if i % 250 == 0:
                print(i, windows, assigned, targets, positives, flush=True)
    print('Windows, assigned targets, targets, positive cells:', windows, assigned, targets, positives)


if __name__ == '__main__':
    build()
