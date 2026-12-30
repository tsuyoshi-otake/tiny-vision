#!/usr/bin/env bash
# Compare transferred and re-fitted heads only after every input shard is ready.
set -euo pipefail
: "${T7:?set T7 to the training directory}" "${1:?pass the stage name, e.g. y14}"
export T6="$T7/$1" BASE_BIN="$T7/$1.bin"
mkdir -p "$T6"
bash train/miner8.sh >"$T6/mine.log" 2>&1
node train/dev8.cjs ref/patch2.bin,-.6,1.5 experiments/head/m0-20.bin,-.05,.4 >"$T6/transfer.log"
UNITS=2 python train/postfit.py >"$T6/fit.log"
python train/patchfit.py >>"$T6/fit.log"
python train/joint8.py --root "$T6" --out "$T6/joint.bin" >>"$T6/fit.log"
node train/dev8.cjs "$T6/patchrank.bin,-.6,1.5" "$T6/joint.bin,-.05,.4" >"$T6/native.log"
