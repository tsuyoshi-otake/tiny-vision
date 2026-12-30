"""Recover the training data order and the two v23 proposal branches, offline."""
import argparse
import csv
from hashlib import sha256
import json
from pathlib import Path
import subprocess
import sys

from PIL import Image

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(ROOT/'train/focus15'))
from focus import photos
from raw import readsplit, run

NEG_SHA = '0ea353d22c871ce97b27c94d015f1f1befc45161bf4df2d6f9f2cd83e87ccc71'
STAGES = {
    'atss6': 'f0c8fd386971226f2b34045eb44b03e1cc0dc6d52b3f1e65bdec195abd32bb65',
    'focus2e10': 'b849f164f947c25a55c1696cddcd48e6af305c58d2aa7120472702b2f27dd197',
}


def negatives(folder):
    path = ROOT/'corpus/neg6.csv'
    assert sha256(path.read_bytes()).hexdigest() == NEG_SHA
    with path.open(newline='') as f:
        rows = [r for r in csv.DictReader(f) if r['license_id'] == '4']
    assert len(rows) == 695
    samples = []
    for r in rows[:250]:
        i = int(r['image_id'])
        file = folder.resolve()/f'{i:012d}.jpg'
        assert r['n_instances'] == r['n_ignore'] == '0'
        assert sha256(file.read_bytes()).hexdigest() == r['sha256'], file
        with Image.open(file) as im:
            w, h = im.size
        samples.append(dict(id=i, file=str(file), width=w, height=h, gt=[], ignore=[]))
    return samples


def manifests(folder):
    # The last 3 extra photos complete the original convolution batch only.
    train, more, neg = readsplit('train'), photos()[:240], negatives(folder)
    ids = {r['id'] for r in train+more+neg}
    assert len(ids) == 1113+240+250
    Path('images24.json').write_text(json.dumps(dict(train=train+more, neg=neg)))
    return train, more


def proposals(train, more):
    import torch
    from model14 import Grid, encode

    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    for name, digest in STAGES.items():
        stage = encode(Path(name+'.raw').read_bytes())
        assert sha256(stage).hexdigest() == digest, name
        net = Grid(stage, last=0)
        dest = Path('raw_'+name)
        dest.mkdir(exist_ok=True)
        # As in scale14, 16 photos per batch. Start a fresh batch at more.json.
        for rows in (train, more):
            for i in range(0, len(rows), 16):
                run(rows[i:i+16], net, dest)
                if i % 160 == 0:
                    print(name, i, 'of', len(rows), flush=True)


if __name__ == '__main__':
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('neg6', type=Path, help='directory of existing train2017 JPEGs')
    args = cli.parse_args()
    if not __debug__:
        cli.error('do not disable assertions')
    groups = manifests(args.neg6)
    subprocess.run(['node', HERE/'gen24.cjs', 'grids'], check=True)
    proposals(*groups)
