#!/usr/bin/env bash
# From the repo root. No benchmark/confirmation labels enter optimization.
set -euo pipefail
data=${1:?usage: bash train/power28/retrain.sh DATA NEW_CACHE [JOBS]}
t=${2:?use a new cache directory}
jobs=${3:-4}
d=train/power28
export OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 OMP_NUM_THREADS=1
mkdir "$t"
python -B train/wide26/lists.py --root "$data" --verify
node train/tail27/sample.cjs "$data/fit.json" "$t/fit" "$jobs"
python -B train/tail27/targets.py "$data/fit.json" "$t/fit" "$t/samples.bin"
for n in 0 1.5 5;do
 python -B "$d/train_power.py" "$t/samples.bin" "$t/$n.bin" --wide "$n"
done
for split in cal dev;do
 node "$d/grid.cjs" "$data/$split.json" "$t/$split" "$jobs" "$t/0.bin" "$t/1.5.bin" "$t/5.bin"
done
for n in 0 1.5 5;do
 node "$d/features.cjs" "$data/cal.json" "$t/cal" "$t/$n.bin" "$t/feat-$n.dat"
 python -B "$d/calibrate.py" "$data/cal.json" "$t/feat-$n.dat" "$t/$n.bin" "$t/rank-$n.bin"
done
node "$d/choose.cjs" "$data/dev.json" "$t" "$t/vision-power.bin" > "$t/dev.json"
python -B "$d/sparse.py" "$data/cal.json" "$t/cal" "$t/vision-sparse.bin"
node "$d/sparse.cjs" "$data/dev.json" "$t/dev" "$t/vision-sparse.bin" > "$t/sparse-dev.json"
for name in power sparse;do
 cmp "$d/vision-$name.bin" "$t/vision-$name.bin"
done
