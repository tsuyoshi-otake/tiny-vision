#!/bin/sh
set -eu
cd "$(dirname "$0")"
gcc -Oz -fno-tree-loop-im -fno-tree-ter -fno-align-functions -fno-align-jumps -fno-align-labels -fno-align-loops -fno-tree-vectorize -mavx2 -fno-strict-aliasing -nostdlib -no-pie -ffreestanding -fno-builtin -fno-pie \
  -fno-stack-protector -fno-asynchronous-unwind-tables -fno-unwind-tables -fno-ident \
  -fno-tree-loop-distribute-patterns -Wl,-T,../hl.ld,--build-id=none -o debug.elf detect.c
size -A debug.elf
python3 - <<'PY'
import os, struct
# Keep the complete ELF header, executable segment and three program headers.
# Only the offline symbol tables and section directory are dropped.
data=bytearray(open('debug.elf','rb').read())
end=struct.unpack_from('<Q',data,64+32)[0]
assert struct.unpack_from('<Q',data,64+56+32)[0]==0
assert 0<end<=5000, end
data[40:48]=bytes(8)
data[58:64]=bytes(6)
open('person','wb').write(data[:end])
os.chmod('person',0o755)
PY
wc -c person
sha256sum person
