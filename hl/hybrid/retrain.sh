#!/usr/bin/env bash
# From the repository root, pass the existing trainset directory and a scratch directory.
# Only the ranking, box adjustment and operating point are refit. The two source
# detectors are frozen. Use the exact scikit-learn version in REPLAY.md.
set -euo pipefail
source_dir=$1
scratch=$2
lanes=${LANES:-6}
(( lanes >= 1 ))
mkdir -p "$scratch"/{run,export}
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
for mode in local rescue hybrid coarse local-flip rescue-flip hybrid-flip coarse-flip; do
  pids=()
  for ((i=0;i<lanes;i++)); do
    node hl/hybrid/extract.cjs "$source_dir" "$scratch/run" "$mode" "$i" "$lanes" &
    pids+=("$!")
  done
  failed=0
  for pid in "${pids[@]}"; do wait "$pid" || failed=1; done
  (( ! failed ))
done
for mode in local rescue hybrid coarse local-aug rescue-aug hybrid-aug coarse-aug; do
  python3 -B hl/hybrid/fit.py "$source_dir" "$scratch/run" "$scratch" "$mode"
done
python3 -B hl/hybrid/pack.py "$scratch" "$scratch/export"
cmp "$scratch/export/rank.json" hl/hybrid/rank.json
cmp "$scratch/export/results/search.json" hl/hybrid/results/search.json
