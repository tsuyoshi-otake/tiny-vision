#!/bin/sh
set -eu
cd "$(dirname "$0")"
test "$(wc -c < cnn.f16)" -eq 107500
temp=$(mktemp -d)
trap 'rm -rf "$temp"' EXIT
gcc -O3 -ffast-math -mavx2 -mfma -mf16c -nostdlib -no-pie -ffreestanding -fno-builtin -fno-pie \
  -fno-stack-protector -fno-asynchronous-unwind-tables -fno-unwind-tables -fno-ident \
  -fno-tree-loop-distribute-patterns -Wl,-T,../hl.ld,--build-id=none -o "$temp/debug.elf" verify.c
size -A "$temp/debug.elf"
python3 - "$temp/debug.elf" <<'PY'
import os, struct, sys
data=bytearray(open(sys.argv[1],'rb').read())
end=struct.unpack_from('<Q',data,64+32)[0]
assert struct.unpack_from('<Q',data,64+56+32)[0]==0
assert 107500<end<=160000,end
data[40:48]=bytes(8)
data[58:64]=bytes(6)
open('verify-boxes','wb').write(data[:end])
os.chmod('verify-boxes',0o755)
PY
wc -c verify-boxes
sha256sum verify-boxes
