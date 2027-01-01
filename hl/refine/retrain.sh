#!/usr/bin/env bash
# Usage from the repository root: bash hl/refine/retrain.sh TRAINSET SCRATCH
# Write new weights under SCRATCH and check equivalence to the measured copy.
set -euo pipefail
trainset=$1
tmp=$2
lanes=${LANES:-4}
(( lanes > 0 ))
mkdir -p "$tmp"/{run,export}
export OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 OMP_NUM_THREADS=4
work=hl/refine
for mode in local local-flip; do
  pids=()
  for ((i=0;i<lanes;i++)); do
    node hl/hybrid/extract.cjs "$trainset" "$tmp/run" "$mode" "$i" "$lanes" &
    pids+=("$!")
  done
  failed=0
  for pid in "${pids[@]}"; do wait "$pid" || failed=1; done
  (( ! failed ))
  node "$work/extract-delta.cjs" "$trainset" "$tmp/run" "$mode"
done
python3 -B "$work/fit_delta.py" "$trainset" "$tmp/run" "$tmp/export/delta.json"
node "$work/collect.cjs" "$trainset" "$tmp/run" "$tmp/p.json"
gcc -O3 -ffast-math -mavx2 -mfma -fPIC -shared -x c "$work/descriptor.h" -o "$tmp/desc.so"
python3 -B "$work/mine.py" "$trainset" "$tmp"
python3 -B "$work/train.py" "$tmp" | tee "$tmp/train.log"
gcc -O3 -ffast-math -mavx2 -mfma -mf16c -fPIC -shared -DTESTLIB "$work/verify.c" -o "$tmp/check.so"
python3 -B "$work/export.py" "$tmp" "$tmp/export"
cmp "$work/delta.json" "$tmp/export/delta.json"
cmp "$work/cnn.f16" "$tmp/export/cnn.f16"
node "$work/develop.cjs" "$trainset" "$tmp" collect
node "$work/develop.cjs" "$trainset" "$tmp" search
cmp "$work/calibration.json" "$tmp/calibration.json"
cmp "$work/results/search.json" "$tmp/search.json"
node "$work/develop.cjs" "$trainset" "$tmp" verify | cmp - "$work/results/development.json"
