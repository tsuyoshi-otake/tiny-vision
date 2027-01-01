"""Verify the recovered training inputs, CNN epochs and every quantized ranker."""
from pathlib import Path
import argparse
import hashlib
import json


def digest(path):
    with path.open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()


def check(folder):
    ref = json.loads((Path(__file__).resolve().parent/'results/training.json').read_text())
    assert digest(folder/'patches.bin') == ref['patches']['sha256']
    epochs = [json.loads(s) for s in (folder/'stable.log').read_text().splitlines()]
    assert [r['sha256'] for r in epochs] == [r['sha256'] for r in ref['stable']]
    assert digest(folder/'stable/body.bin') == epochs[-1]['sha256']
    fits = [json.loads(s) for s in (folder/'rank.log').read_text().splitlines()]
    assert len(fits) == len(ref['calibration']) == 4
    checked = 0
    for record, expected in zip(fits, ref['calibration'], strict=True):
        for k in ['view', 'samples', 'positive', 'novel', 'small']:
            assert record[k] == expected[k]
        for a, b in zip(record['classifiers'], expected['classifiers'], strict=True):
            for k in ['key', 'pairs', 'sha256']:
                assert a[k] == b[k]
            file = folder / f"{a['key']}-{record['view']}.bin"
            assert file.stat().st_size == 23 and digest(file) == b['sha256']
            checked += 1
    assert checked == 20
    print(f'Hashes match for patches, {len(epochs)} epochs and {checked} rankers.')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('cache', type=Path)
    args = parser.parse_args()
    if not __debug__:
        parser.error('Run without -O')
    check(args.cache)
