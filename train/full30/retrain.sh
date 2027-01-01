#!/usr/bin/env bash
# Run from the repo root. Fixed evaluation images are not read by this script.
set -euo pipefail
data=${1:?usage: bash train/full30/retrain.sh DATA NEW_CACHE [JOBS]}
t=${2:?use a new cache directory}
jobs=${3:-4}
d=train/full30
export OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 OMP_NUM_THREADS=1
mkdir "$t"
bash "$d/build.sh"
python -B train/wide26/lists.py --root "$data" --verify
node "$d/sample.cjs" "$data/fit.json" "$t/samples" "$jobs"
node "$d/merge.cjs" "$data/fit.json" "$t/samples" "$t/patches.bin"
python -B "$d/teacher.py" "$t/patches.bin" "$t/teacher"
node train/joint29/primary.cjs "$data/dev.json" "$t/base" "$jobs"
for n in 16 64 2;do
 python -B "$d/train.py" "$t/teacher" "$t/fit-$n" "$n"
 node "$d/streams.cjs" "$data/dev.json" "$t/dev-$n" "$jobs" "$t/fit-$n/body.bin"
done
# In this negative control, both gains in each block and all readout changes
# are disabled. The input file only supplies a reproducible cache key.
node "$d/streams.cjs" "$data/dev.json" "$t/frozen" "$jobs" "$t/fit-16/epoch-1.bin" frozen
node "$d/choose.cjs" "$data/dev.json" "$t" "$t/vision-full.bin" 16 64 2 > "$t/dev.json"
node "$d/audit.cjs" "$data/dev.json" "$t" > "$t/audit.json"
cmp "$t/vision-full.bin" "$d/vision-full.bin"
