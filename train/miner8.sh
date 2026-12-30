#!/usr/bin/env bash
# Process one shard at a time. Reuse .done/.ready files only with the same model and images.
set -euo pipefail
: "${BASE_BIN:?set BASE_BIN to the packed stage}" "${T6:?set T6 to the cache directory}"
export ONEDNN_PRIMITIVE_CACHE_CAPACITY=24 DNNL_PRIMITIVE_CACHE_CAPACITY=24
mkdir -p "$T6"
g++ -O3 -ffp-contract=off -march=native -shared -fPIC train/grid.cpp -o "$T6/grid.so"
for spec in dev4:1 dev:1 dev5:1 bgdev6:1 crowd:3 train6:3 neg6:3 train5:3 train7nc:3 "$@"; do
  group=${spec%:*}
  n=${spec##*:}
  for ((j=0; j<n; j++)); do
    k="$group-$j"
    if [[ ! -f "$T6/$k.done" ]]; then
      python train/continue8.py "$group:$j:$n"
    fi
    if [[ ! -f "$T6/$k.ready" ]]; then
      node train/postfeat.cjs "$k"
      touch "$T6/$k.ready"
    fi
  done
done
