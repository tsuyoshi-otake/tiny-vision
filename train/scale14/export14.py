"""Write the two unfrozen convolution layers and regression head as a 670-byte suffix."""
import argparse
from hashlib import sha256
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / 'train'))
from entropy7 import decode, encode


def suffix(stage):
    raw = decode(stage)
    base = decode((ROOT / 'release/vision-5k-v13.bin').read_bytes())
    if len(raw) != 2035 or encode(raw) != stage:
        raise ValueError('Expected a canonical grid stage')
    if raw[:1269] != base[:1269] or raw[1845:1941] != base[1845:1941]:
        raise ValueError('The three frozen layers differ from v13')
    return raw[1269:1845] + raw[1941:2035]


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('tags', nargs='*', default=['atss6'])
    for tag in parser.parse_args().tags:
        if not tag.isalnum():
            parser.error('Expected a model tag, such as atss6')
        out = suffix((Path('net') / (tag+'.bin')).read_bytes())
        path = Path('net') / (tag+'.suffix')
        path.write_bytes(out)
        print(path, len(out), 'bytes', sha256(out).hexdigest())
