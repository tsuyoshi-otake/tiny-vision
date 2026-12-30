"""Encode both auxiliary grids relative to the unchanged v13 grid."""
from pathlib import Path

import numpy as np

from focus import ROOT, START
from export14 import decode


def pack(values):
    # Same 256-slot frequency allocation as entropy7, applied only to the
    # modulo-eight differences in the trainable layers.
    hist = np.bincount(values, minlength=8)
    freq = np.ones(8, int)
    for _ in range(248):
        freq[np.argmax(hist*np.log1p(1/freq))] += 1
    start = np.cumsum(freq)-freq
    lower = state = 1 << 23
    stack = []
    for i in values[::-1]:
        n = int(freq[i])
        while state >= lower*n:
            stack.append(state % 256)
            state //= 256
        state = state//n*256 + int(start[i]) + state % n
    return freq[:7].astype('u1').tobytes() + state.to_bytes(4, 'little') + bytes(stack[::-1])


def codes(raw, start):
    data = np.frombuffer(raw[start:1845], 'u1')
    return np.unpackbits(data, bitorder='little').reshape(-1, 3) @ [1, 2, 4]


def delta(base, path, n):
    grid = decode(path.read_bytes())
    start = 1269 if n == 3 else 837
    affine = 1845 + 32*n
    if base[:start] != grid[:start] or base[1845:affine] != grid[1845:affine]:
        raise ValueError(f'Frozen layers in {path} differ from v13')
    return pack((codes(grid, start)-codes(base, start)) % 8) + grid[affine:]


if __name__ == '__main__':
    base = decode((ROOT / 'release/vision-5k-v13.bin').read_bytes())
    a = delta(base, START, 3)
    b = delta(base, Path('net/focus2e10.bin'), 2)
    Path('net/deltas.bin').write_bytes(a+b)
    print('Grid bytes', len(a), '+', len(b), '=', len(a+b))
