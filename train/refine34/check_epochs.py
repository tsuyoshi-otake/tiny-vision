"""Verify the stable spatial kernels before using cached B proposals."""
import hashlib
import json
from pathlib import Path
import sys


def check(root):
    path = Path(__file__).resolve().parents[1]/'focus33/results/training.json'
    previous = json.loads(path.read_text())['stable']
    epochs = [json.loads(line) for line in (root/'stable.log').read_text().splitlines()]
    for epoch in epochs:
        del epoch['seconds']
    if len(epochs) != 8 or [r['sha256'] for r in previous] != [r['sha256'] for r in epochs]:
        raise ValueError('Retrained CNN differs from the frozen feature cache')
    model = (root/'stable/body.bin').read_bytes()
    if hashlib.sha256(model).hexdigest() != epochs[-1]['sha256']:
        raise ValueError('Final CNN body mismatch')
    return dict(epochs=epochs, lossesMatch=epochs == previous)


if __name__ == '__main__':
    print(json.dumps(check(Path(sys.argv[1])), indent=2))
