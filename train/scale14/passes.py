"""Cache proposals for each trained grid. Run passes.py dev/atss6 for v14."""
import argparse
import os
from pathlib import Path

import torch

from model14 import Grid
from raw import scan, SPLITS


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('requests', nargs='+', metavar='split/tag')
    args = parser.parse_args()
    torch.set_num_threads(int(os.getenv('THREADS', '2')))
    torch.set_num_interop_threads(1)
    for request in args.requests:
        split, _, tag = request.partition('/')
        if split not in SPLITS or not tag or not tag.isalnum():
            parser.error(f'Expected train/<tag> or dev/<tag>, got {request}')
        stage = Path('net') / (tag+'.bin')
        scan(split, Grid(stage, last=0), 'raw_'+tag)


if __name__ == '__main__':
    main()
