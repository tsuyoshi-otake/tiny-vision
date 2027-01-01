#!/usr/bin/env bash
# Run at repository root with prepared COCO data. Never load evaluation images here.
set -euo pipefail
data=${1:?usage: bash train/focus33/retrain.sh DATA NEW_CACHE [JOBS]}
t=${2:?choose a new directory}
jobs=${3:-4}
d=train/focus33
export OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 OMP_NUM_THREADS=1
mkdir "$t"
bash train/direct32/build.sh
python -B train/wide26/lists.py --root "$data" --verify
node train/full30/sample.cjs "$data/fit.json" "$t/samples" "$jobs"
node train/full30/merge.cjs "$data/fit.json" "$t/samples" "$t/patches.bin"
python -B train/direct32/prepare.py "$t/patches.bin" "$t/fit"
python -B train/direct32/fit.py "$t/fit" "$t/stable" stable |tee "$t/stable.log"
node -e 'const {stable}=require("./train/focus33/extract.cjs")
 const {digest}=require("./train/wide26/trace.cjs")
 require("node:assert/strict").equal(digest(require("fs").readFileSync(process.argv[1])),stable)' "$t/stable/body.bin"
for split in dev cal;do
 node train/direct32/grid.cjs "$data/$split.json" "$t/$split" "$jobs" "$t/stable/body.bin"
 node "$d/views.cjs" "$data/$split.json" "$t/$split-views" "$jobs"
done
node "$d/coverage.cjs" "$data/dev.json" "$t" > "$t/coverage.json"
node "$d/extract.cjs" "$data/cal.json" "$t" 0 1 2 3
python -B "$d/train.py" "$t" 0 1 2 3 |tee "$t/rank.log"
python -B "$d/check_fit.py" "$t"
node "$d/choose.cjs" "$data/dev.json" "$t" "$t/vision-single.bin" 0 > "$t/single-dev.json"
node "$d/funnel.cjs" "$data/dev.json" "$t" "$t/vision-single.bin" > "$t/single-funnel.json"
cmp "$t/vision-single.bin" "$d/vision-single.bin"
node "$d/verify.cjs" "$data/dev.json" "$t" "$t/vision-single.bin" > "$t/single-verify.json"
node "$d/choose.cjs" "$data/dev.json" "$t" "$t/vision-focus.bin" 0 1 2 3 > "$t/dev.json"
node "$d/funnel.cjs" "$data/dev.json" "$t" "$t/vision-focus.bin" > "$t/funnel.json"
node "$d/verify.cjs" "$data/dev.json" "$t" "$t/vision-focus.bin" > "$t/verify.json"
cmp "$t/vision-focus.bin" "$d/vision-focus.bin"
