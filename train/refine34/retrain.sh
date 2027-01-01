#!/usr/bin/env bash
# Run at repository root. Only use a previous cache from the matching
# focus33 run if you want to reuse its frozen inputs and candidates.
set -euo pipefail
data=${1:?usage: bash train/refine34/retrain.sh DATA NEW_CACHE [JOBS] [FOCUS33_CACHE]}
t=${2:?choose a new cache directory}
jobs=${3:-4}
old=${4:-}
d=train/refine34
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
mkdir "$t"
bash train/direct32/build.sh
python -B train/wide26/lists.py --root "$data" --verify
if [[ -z "$old" ]]; then
 old="$t/inputs"
 mkdir "$old"
 node train/full30/sample.cjs "$data/fit.json" "$old/samples" "$jobs"
 node train/full30/merge.cjs "$data/fit.json" "$old/samples" "$old/patches.bin"
 python -B train/direct32/prepare.py "$old/patches.bin" "$old/fit"
fi
python -B train/direct32/fit.py "$old/fit" "$t/stable" stable |tee "$t/stable.log"
python -B "$d/check_epochs.py" "$t" >"$t/epochs.json"
for split in cal dev;do
 if [[ -z "${4:-}" ]];then
  node train/direct32/grid.cjs "$data/$split.json" "$old/$split" "$jobs" "$t/stable/body.bin"
  node train/focus33/views.cjs "$data/$split.json" "$old/$split-views" "$jobs"
 fi
 node "$d/cache.cjs" "$data/$split.json" "$t/$split" "$jobs" "$old" "$split"
done
node "$d/extract.cjs" "$data/cal.json" "$old" "$t"
mkdir -p "$t/output/results"
bash "$d/fit.sh" "$t" "$t/heads" >"$t/output/results/heads.json"
for kind in plain hybrid;do
 node --max-old-space-size=2400 "$d/search.cjs" "$data" "$old" "$t" "$t/$kind" "$kind" >"$t/output/results/$kind.json"
done
node "$d/freeze.cjs" "$data" "$old" "$t" "$t/output" >"$t/output/results/selection.json"
for variant in refine single;do
 cmp "$t/output/vision-$variant.bin" "$d/vision-$variant.bin"
 cmp "$t/output/results/$variant-dev.json" "$d/results/$variant-dev.json"
done
node "$d/verify.cjs" "$data/dev.json" "$old" "$t" > "$t/verify.json"
echo "Both models and development reports match."
