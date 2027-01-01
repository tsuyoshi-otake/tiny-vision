#!/usr/bin/env bash
# Regenerate both learned components. Do not modify the measured files.
# Run from project root. Argument 3 is the previous verifier's FP32 checkpoint.
set -euo pipefail
src=$(realpath "$1")
mkdir -p "$2"
out=$(realpath "$2")
prior=$(realpath "$3")
base=hl/expand
cache=$out/candidates
new=$out/tuned
old=$out/untuned
mkdir -p "$cache" "$new" "$old"
export OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 OMP_NUM_THREADS=4
bash "$base/extract.sh" "$src" "$cache"
python3 -B "$base/coverage.py" "$src" --cached "$cache/dev0.bin" > "$out/coverage.json"
cmp "$out/coverage.json" "$base/results/coverage.json"
OMP_WAIT_POLICY=PASSIVE python3 -B "$base/fit.py" "$src" "$cache" | tee "$out/head.log"
cmp "$cache/rank.f16" "$base/head.f16"
node "$base/patches.cjs" "$src" "$cache" "$new/p.json"
gcc -O3 -ffast-math -mavx2 -mfma -fPIC -shared -x c hl/refine/descriptor.h -o "$new/desc.so"
python3 -B hl/refine/mine.py "$src" "$new"
python3 -B "$base/tune.py" "$new" "$prior" | tee "$new/train.log"
gcc -O3 -ffast-math -mavx2 -mfma -mf16c -fPIC -shared -DTESTLIB hl/refine/verify.c -o "$new/check.so"
python3 -B hl/refine/export.py "$new" "$new"
cmp "$new/cnn.f16" "$base/cnn.f16"
bash "$base/verifier.sh" "$new"
cmp "$new/bin/verify-boxes" "$base/verify-boxes"
for d in "$old" "$new"; do
    if [[ $d == "$old" ]]; then
        binary=$(realpath hl/refine/verify-boxes)
        prefix=prior-
    else
        binary="$new/bin/verify-boxes"
        prefix=
    fi
    node "$base/develop.cjs" "$src" "$d" dev '{}' "$binary"
    node "$base/develop.cjs" "$src" "$d" search
    node "$base/develop.cjs" "$src" "$d" support
    cmp "$d/search.json" "$base/results/${prefix}search.json"
    cmp "$d/context.json" "$base/results/${prefix}context.json"
done
cmp "$new/calibration.json" "$base/calibration.json"
node "$base/develop.cjs" "$src" "$new" check | cmp - "$base/results/development.json"
