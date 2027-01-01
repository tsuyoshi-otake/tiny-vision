#!/usr/bin/env bash
# Fit scoring models on the calibration set, replay on dev and reproduce
# the previously selected candidate. No fixed-set scores are consulted.
set -euo pipefail
d=train/wide26
data=${1:?Specify data directory}
cache=${2:?Specify cache directory}
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
fit_scorer() {
  local tag=$1 ratio=$2 mask=$3 name=$4
  shift 4
  local head="$cache/head$ratio.bin" output="$cache/rank-$name.bin"
  python -B "$d/rank.py" "$data/cal.json" "$cache/cal-$tag" "$head" "$output" --mask "$mask" "$@"
  node "$d/replay.cjs" "$data/dev.json" "$cache/dev-$tag" "$head" "$output" "$ratio" "$mask" > "$cache/dev-$name.json"
  node "$d/verify.cjs" "$data/dev.json" "$cache/dev-$tag" "$head" "$output" "$ratio" "$mask" > "$cache/second-$name.json"
}
fit_scorer feat 74 127 main
fit_scorer alt 37 127 control
fit_scorer off 74 63 off
fit_scorer feat 74 127 soft --quality .6 --power 0 --regularization 25
fit_scorer feat 74 127 residual --residual
fit_scorer feat 74 127 focus --residual --focus --regularization 35
node "$d/summarize.cjs" "$cache" > "$cache/development.json"
node "$d/detector.cjs" "$cache/head74.bin" "$cache/rank-focus.bin" "$d/settings.json" "$cache/vision-5k-wide.bin"
cmp "$cache/vision-5k-wide.bin" "$d/vision-5k-wide.bin"
