#!/usr/bin/env bash
# From the repo root, reuse a completed full30 training cache.
set -euo pipefail
data=${1:?usage: bash train/rerank31/retrain.sh DATA CACHE30 NEW_CACHE31 [JOBS]}
prev=${2:?expected the full30 cache directory}
t=${3:?specify a new cache directory}
jobs=${4:-4}
d=train/rerank31
export OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 OMP_NUM_THREADS=1
mkdir "$t"
bash train/full30/build.sh
python -B train/wide26/lists.py --root "$data" --verify
for split in cal dev; do
 node "$d/features.cjs" "$data/$split.json" "$t/$split-reference" "$jobs"
done
for k in 2 16 64;do
 cp "$prev/fit-$k/body.bin" "$t/$k.bin"
 ln -s "$(realpath "$prev/dev-$k")" "$t/dev-$k"
 node train/full30/streams.cjs "$data/cal.json" "$t/cal-$k" "$jobs" "$t/$k.bin"
 for view in 0 1 2 3;do
  node "$d/features.cjs" --features "$data/cal.json" "$t" "$k" "$view" "$t/$k-$view.dat"
  python -B "$d/calibrate.py" "$data/cal.json" "$t" "$k" "$view" > "$t/$k-$view.json"
 done
done
node "$d/choose.cjs" "$data/dev.json" "$t" "$t/vision-rerank.bin" 2 16 64 > "$t/dev.json"
cmp "$t/vision-rerank.bin" "$d/vision-rerank.bin"
