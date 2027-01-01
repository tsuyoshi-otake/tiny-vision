#!/usr/bin/env bash
# From the repository root. Never read the fixed evaluation pictures here.
set -euo pipefail
data=${1:?usage: bash train/direct32/retrain.sh DATA NEW_CACHE [JOBS] [PATCHES_BIN]}
t=${2:?use an empty new directory}
jobs=${3:-4}
d=train/direct32
export OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 OMP_NUM_THREADS=1
mkdir "$t"
bash "$d/build.sh"
python -B train/wide26/lists.py --root "$data" --verify
if [[ -z ${4:-} ]]; then
 node train/full30/sample.cjs "$data/fit.json" "$t/samples" "$jobs"
 node train/full30/merge.cjs "$data/fit.json" "$t/samples" "$t/patches.bin"
fi
python -B "$d/prepare.py" "${4:-$t/patches.bin}" "$t/fit"
keys=(balanced wide stable)
bodies=()
for k in "${keys[@]}";do
 python -B "$d/fit.py" "$t/fit" "$t/$k" "$k" | tee "$t/$k.log"
 bodies+=("$t/$k/body.bin")
done
for split in cal dev;do
 node "$d/grid.cjs" "$data/$split.json" "$t/$split" "$jobs" "${bodies[@]}"
done
node train/joint29/primary.cjs "$data/dev.json" "$t/base" "$jobs"
for k in "${keys[@]}";do
 node "$d/features.cjs" "$data/cal.json" "$t" "$k"
 for v in 0 1 2;do
  python -B "$d/calibration.py" "$data/cal.json" "$t" "$k" "$v" | tee -a "$t/calibration.log"
 done
done
node "$d/choose.cjs" "$data/dev.json" "$t" "$t/vision-direct.bin" > "$t/dev.json"
node "$d/check.cjs" "$data/dev.json" "$t" "$t/vision-direct.bin" > "$t/verify.json"
python -B "$d/inspect_model.py" "$t/vision-direct.bin" --fit "$t/fit" > "$t/kernels.json"
cmp "$t/vision-direct.bin" "$d/vision-direct.bin"
