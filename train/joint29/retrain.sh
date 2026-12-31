#!/usr/bin/env bash
# Run from the repository root. Keep fixed evaluation out of model selection.
set -euo pipefail
data=${1:?usage: bash train/joint29/retrain.sh DATA NEW_CACHE [JOBS]}
t=${2:?use a new cache directory}
jobs=${3:-4}
d=train/joint29
export OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 OMP_NUM_THREADS=1
mkdir "$t"
python -B train/wide26/lists.py --root "$data" --verify
node train/tail27/sample.cjs "$data/fit.json" "$t/fit" "$jobs"
python -B train/tail27/targets.py "$data/fit.json" "$t/fit" "$t/samples.bin"
node "$d/primary.cjs" "$data/dev.json" "$t/base" "$jobs"
for n in 0 1 8;do
 python -B "$d/joint.py" "$t/samples.bin" "$n" "$t/$n.bin"
 node "$d/grid.cjs" "$data/dev.json" "$t/dev-$n" "$jobs" "$t/$n.bin"
done
node "$d/primary.cjs" --report "$data/dev.json" "$t" "$t/base" 0 1 8 > "$t/primary.json"
n=$(node -p "JSON.parse(require('node:fs').readFileSync(process.argv[1])).chosen" "$t/primary.json")
node "$d/grid.cjs" "$data/cal.json" "$t/cal" "$jobs" "$t/$n.bin"
node train/power28/features.cjs "$data/cal.json" "$t/cal" "$t/$n.bin" "$t/features.dat"
python -B train/power28/calibrate.py "$data/cal.json" "$t/features.dat" "$t/$n.bin" "$t/rank.bin"
node "$d/choose.cjs" "$data/dev.json" "$t" "$t/vision-joint.bin" > "$t/selection.json"
node "$d/grid.cjs" "$data/dev.json" "$t/frozen" "$jobs" "$t/$n.bin" frozen
node "$d/ablate.cjs" "$data/dev.json" "$t" "$t/vision-joint.bin" > "$t/frozen.json"
cmp "$t/vision-joint.bin" "$d/vision-joint.bin"
