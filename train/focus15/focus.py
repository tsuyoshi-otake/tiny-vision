"""Shared inputs for the v15 experiment. Run from the v14 training work directory."""
from hashlib import sha256
import json
import os
from pathlib import Path
import sys

HERE = Path(__file__).resolve().parent
ROOT = Path(os.environ.get('TV_ROOT', HERE.parents[1])).resolve()
sys.path.insert(0, str(ROOT / 'train/scale14'))
START = Path('net/atss6.bin')


def photos():
    rows = json.loads((Path(os.environ['PEOPLE_ROOT']) / 'more.json').read_text())
    ids = ','.join(str(r['id']) for r in rows)
    # The crop sampler consumes its RNG in this order, independently of mining.
    if (sha256(ids.encode()).hexdigest() != '580fdc88ab945ed252d40e2f46af5a62ac2d0b0d4b1a02cbb2c053682f8f92ce'
            or sum(len(r['gt']) for r in rows) != 5324):
        raise ValueError('Unexpected more.json training list or target count')
    return rows


def cpu():
    import torch

    torch.set_num_threads(int(os.getenv('THREADS', '2')))
    torch.set_num_interop_threads(1)
