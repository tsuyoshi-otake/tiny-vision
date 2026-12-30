"""Mine negatives on the extra photos only, with q12 and one CPU thread."""
from contextlib import chdir
import json
from pathlib import Path

import torch

from focus import HERE, photos
from model14 import Grid
from raw import run


def batches():
    # raw.run vertically joins levels with equal padded width. Preserve the
    # original batch shapes and input order without depending on download times.
    rows = {r['id']: r for r in photos()}
    ids = json.loads((HERE / 'batches.json').read_text())
    if sorted(i for batch in ids for i in batch) != sorted(rows):
        raise ValueError('Mining batches and more.json IDs differ')
    return [[rows[i] for i in batch] for batch in ids]


def main():
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    grid = Grid('net/q12.bin', last=0)
    groups = batches()
    with chdir('extra'):
        dest = Path('raw')
        dest.mkdir(exist_ok=True)
        for i, group in enumerate(groups):
            run(group, grid, dest)
            if i % 10 == 0:
                print('Mining', i+1, 'of', len(groups), flush=True)


if __name__ == '__main__':
    main()
