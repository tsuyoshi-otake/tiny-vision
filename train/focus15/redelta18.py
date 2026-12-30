"""Re-encode B relative to A using only the two original v15 delta streams."""
import argparse
from pathlib import Path

import numpy as np

from deltas import ROOT, pack


def offsets(data, count):
    # Decode only the modulo-eight differences. The shared base cancels out.
    freq = list(data[:7])
    freq.append(256 - sum(freq))
    if min(freq) <= 0:
        raise ValueError('Invalid frequency table')
    start = (np.cumsum(freq) - freq).tolist()
    table = [i for i, n in enumerate(freq) for _ in range(n)]
    state = int.from_bytes(data[7:11], 'little')
    pos = 11
    result = np.empty(count, dtype=int)
    for k in range(count):
        slot = state % 256
        value = table[slot]
        result[k] = value
        state = state // 256 * freq[value] + slot - start[value]
        while state < 1 << 23:
            state = state * 256 + data[pos]
            pos += 1
    if pos != len(data) or state != 1 << 23:
        raise ValueError('Invalid delta stream')
    return result


def compact(data):
    a, b = data[:312], data[312:]
    delta_a = offsets(a[:-94], 1152 + 384)
    delta_b = offsets(b[:-126], 1152 + 1152 + 384)
    # Layer 3 of A equals the base. Change only layers 4 and 5 of B.
    delta_b[-len(delta_a):] -= delta_a
    return a + pack(delta_b % 8) + b[-126:]


if __name__ == '__main__':
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('output', type=Path)
    args = cli.parse_args()
    encoded = compact((ROOT / 'person/deltas.bin').read_bytes())
    args.output.write_bytes(encoded)
    print('A', 312, 'B', len(encoded) - 312, 'total', len(encoded))
