#!/usr/bin/env bash
# Usage: bash hl/expand/extract.sh TRAINSET CACHE
set -euo pipefail
mkdir -p "$2"
script=$(dirname "$0")/collect.cjs
pids=()
for i in 0 1 2; do
  node "$script" "$1" "$2" train "$i" 3 > "$2/train$i.log" &
  pids+=("$!")
done
node "$script" "$1" "$2" dev > "$2/dev.log"
for p in "${pids[@]}"; do wait "$p"; done
