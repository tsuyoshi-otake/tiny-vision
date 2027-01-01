"""Check the exact learned spatial kernels used in both F33A model files."""
import argparse
import hashlib
import json
from pathlib import Path
import subprocess
import sys

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / 'direct32'))
from inspect_model import decode, inspect_layers, ablate


def inspect(fit):
    # Decode both native F33A files and wrap their common body in the format
    # expected by the independent direct32 filter analysis.
    script = """
    const fs=require('node:fs'),assert=require('node:assert/strict')
    const {unpack}=require('./codec.cjs')
    const direct=require('../direct32/codec.cjs')
    const both=['single','focus'].map(k=>unpack(fs.readFileSync('vision-'+k+'.bin')))
    const {body,rank}=both[0]
    assert.deepEqual(body,both[1].body)
    process.stdout.write(direct.pack(body,rank,Buffer.alloc(5)))
    """
    wrapper = subprocess.check_output(['node', '-e', script], cwd=HERE)
    net = decode(wrapper)
    stages = inspect_layers(net)
    for i, stage in enumerate(stages):
        for field in ('full', 'old_inputs_only'):
            assert stage[field]['base_rank'] == 16
            assert stage[field]['augmented_rank'] == (24 if i == 4 else 20)
    files = {p.name: hashlib.sha256(p.read_bytes()).hexdigest()
             for p in (HERE/'vision-focus.bin', HERE/'vision-single.bin')}
    result = dict(models=files, stages=stages)
    if fit:
        result['fit'] = ablate(net, fit)
    return result


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--fit', type=Path, help='Optional directory of cached B features')
    args = parser.parse_args()
    print(json.dumps(inspect(args.fit), indent=2, allow_nan=False))
