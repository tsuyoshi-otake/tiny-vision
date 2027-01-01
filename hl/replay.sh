#!/bin/bash
# Run from the repository root. Use empty result directories.
set -euo pipefail
fixed=$1
new=$2
dest=$3
mode=${4:-all}
mkdir -p "$dest"
lanes() {
  local i pid
  local pids=()
  for i in 0 1 2 3; do
    if [ "$1" = base ]; then
      taskset -c "$i" node hl/baseline.cjs "$2" "$3" "$i" 4 "${@:4}" &
    else
      PART=$i N=4 taskset -c "$i" node hl/compare.cjs hl/person "$2" "$3" "$4" "${@:5}" &
    fi
    pids+=("$!")
  done
  for pid in "${pids[@]}"; do wait "$pid"; done
  if [ "$1" = compare ]; then
    SUM=1 N=4 node hl/compare.cjs hl/person "$2" "$3" "$4" "${@:5}"
  fi
}
if [ "$mode" = all ]; then
  lanes base "$fixed" "$dest/base"
  lanes base "$new/data" "$dest/new" "$new/labels.json"
fi
if [ "$mode" != pool ]; then
  lanes compare "$fixed" "$dest/base" "$dest/fixed"
  lanes compare "$new/data" "$dest/new" "$dest/fresh" "$new/labels.json"
fi
taskset -c 0-7 node hl/parallel.cjs hl/person "$fixed" "$dest/base" "$dest/fixed" \
 "$new/data" "$dest/new" "$dest/fresh" "$new/labels.json" > "$dest/pool.json"
