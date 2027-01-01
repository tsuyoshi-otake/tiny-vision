#!/usr/bin/env bash
# From the repository root. Inputs follow train/wide26/prepare.py.
# Use a fresh cache. This script does not run the fixed evaluations.
set -euo pipefail
d=train/tail27
w=train/wide26
data=${1:?usage: bash train/tail27/retrain.sh DATA NEW_CACHE [JOBS]}
t=${2:?provide a new cache directory}
jobs=${3:-4}
export OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 OMP_NUM_THREADS=1
mkdir -p "$t"
python -B "$w/lists.py" --root "$data" --verify
node "$d/sample.cjs" "$data/fit.json" "$t/fit" "$jobs"
python -B "$d/targets.py" "$data/fit.json" "$t/fit" "$t/samples.bin"
for n in 1.5 0 5; do
  python -B "$d/train.py" "$t/samples.bin" "$t/$n.bin" --wide "$n"
done
for split in cal dev; do
  node "$d/grid.cjs" "$data/$split.json" "$t/$split" "$jobs" "$t/1.5.bin" "$t/0.bin" "$t/5.bin"
done
for n in 1.5 0 5; do
  node "$d/features.cjs" "$data/cal.json" "$t/cal" "$t/$n.bin" "$t/feat-$n.dat"
  python -B "$d/rank.py" "$data/cal.json" "$t/feat-$n.dat" "$t/$n.bin" "$t/rank-$n.bin"
  node "$d/replay.cjs" "$data/dev.json" "$t/dev" "$t/$n.bin" "$t/rank-$n.bin" > "$t/dev-$n.json"
done
node "$d/freeze.cjs" "$data/dev.json" "$t" "$t" > "$t/dev.json"
node "$d/check-dev.cjs" "$data/dev.json" "$t/dev" "$t/vision-tail.bin" "$t/vision-lite.bin" > "$t/gates.json"
node "$d/mix.cjs" "$w/vision-5k-wide.bin" "$t/vision-mix.bin"
for id in lite tail mix; do
  cmp "$d/vision-$id.bin" "$t/vision-$id.bin"
done
