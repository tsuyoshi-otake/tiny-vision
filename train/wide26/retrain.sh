#!/usr/bin/env bash
# Run from the repository root. Use an empty cache directory. No network.
set -euo pipefail
d=train/wide26
data=${1:?usage: bash train/wide26/retrain.sh DATA CACHE [JOBS]}
cache=${2:?Specify an empty cache directory}
jobs=${3:-4}
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
mkdir -p "$cache"
python -B "$d/prepare.py" --root "$data"
python -B "$d/lists.py" --root "$data" --verify
python -B "$d/confirm.py" --root "$data" --verify
node "$d/sample.cjs" "$data/fit.json" "$cache/fit-features" "$jobs"
for ratio in 74 37; do
  python -B "$d/head.py" "$data/fit.json" "$cache/fit-features" "$cache/head$ratio.bin" --ratio "$ratio"
done
for split in cal dev; do
  f="$data/$split.json"
  prefix="$cache/$split"
  node "$d/views.cjs" "$f" "$prefix-views" "$jobs"
  node "$d/proposals.cjs" "$f" "$prefix-proposals" "$jobs" "$cache/head74.bin" "$cache/head37.bin"
  node "$d/features.cjs" "$f" "$prefix-feat" "$jobs" "$prefix-proposals" "$prefix-views" "$cache/head74.bin" 0 127
  node "$d/features.cjs" "$f" "$prefix-alt" "$jobs" "$prefix-proposals" "$prefix-views" "$cache/head37.bin" 1 127
  node "$d/features.cjs" "$f" "$prefix-off" "$jobs" "$prefix-proposals" "$prefix-views" "$cache/head74.bin" 0 63
done
node "$d/coverage.cjs" "$data/dev.json" "$cache/dev-proposals" "$cache/dev-views" > "$cache/coverage.json"
bash "$d/calibrate.sh" "$data" "$cache"
