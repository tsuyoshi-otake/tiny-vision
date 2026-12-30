#!/bin/bash
set -euo pipefail
export T6=${T6:-/mnt/t7/q}
export BASE_BIN=${BASE_BIN:-/mnt/t7/q11.bin}
export PROCS=${PROCS:-2}
export MALLOC_ARENA_MAX=2
mkdir -p "$T6"
g++ -O3 -ffp-contract=off -march=native -shared -fPIC train/grid.cpp -o "$T6/grid.so"
python train/renderer.py dev:1 dev4:1 dev5:1 bgdev6:1 crowd:3 train6:3 neg6:3 train5:3 &
pid=$!
for k in dev4-0 dev-0 dev5-0 bgdev6-0 crowd-{0,1,2} train6-{0,1,2} neg6-{0,1,2} train5-{0,1,2}; do
 while [ ! -f "$T6/$k.done" ]; do kill -0 "$pid" 2>/dev/null || { wait "$pid";exit 1; }; sleep 1; done
 if [ ! -f "$T6/$k.ready" ];then node train/postfeat.cjs "$k";touch "$T6/$k.ready"; fi
done
wait "$pid"
for n in 2 4;do
 UNITS=$n python train/postfit.py
 python train/patchfit.py
 cp "$T6/patchrank.bin" "$T6/patch$n.bin"
done
