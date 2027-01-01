"""Export the left half of the horizontally symmetric template."""
import sys
from pathlib import Path

raw = Path(sys.argv[1]).read_bytes()
assert len(raw) == 2048
packed = bytearray()
for j, value in enumerate(raw):
    mirror = (j ^ 112) if j & 8 else (((j ^ 112) & ~7) | ((-j) & 7))
    assert raw[mirror] == value
    if j % 128 < 64:
        packed.append(value)
assert len(packed) == 1024
cutoff = int(sys.argv[2]) if len(sys.argv) > 2 else 238000
print('#define THRESHOLD', cutoff)
print('static const s8 left[D/2]={')
for i in range(0, len(packed), 16):
    print('    ' + ','.join(str(x if x < 128 else x-256) for x in packed[i:i+16]) + ',')
print('};')
