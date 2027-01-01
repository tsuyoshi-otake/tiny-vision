#!/usr/bin/env bash
# Replay the completed round 7 benchmark, preserving all earlier outputs.
# Run from the repository root:
# bash hl/expand/fast-time.sh ../data ../fresh7 ../exp7 [all|fixed|fresh|spot]
# Or use defaults: bash hl/expand/fast-time.sh [all|fixed|fresh|spot]
# Repeat the same command to resume. OUT/fast/ contains the JSON ledgers,
# their SHA-256 checksums and restartable per-image checkpoints.
set -euo pipefail
if (( $# == 0 || $# == 1 )); then
  set -- ../data ../fresh7 ../exp7 "${1:-all}"
fi
if (( $# < 3 || $# > 4 )); then
  echo "Usage: bash $0 FIXED FRESH7 OUT [all|fixed|fresh|spot]" >&2
  exit 2
fi
mode=${4:-all}
case $mode in all|fixed|fresh|spot) ;; *) exit 2 ;; esac
mkdir -p "$3/fast"
exec 9>"$3/bench/expand.lock"
flock -n 9 || { echo "Another timing run is active" >&2; exit 1; }
for stage in fixed fresh spot; do
  if [[ $mode == all || $mode == "$stage" ]]; then
    while true; do
      rc=0
      taskset -c 0-7 node hl/expand/fast-time.cjs "$1" "$2" "$3" "$stage" || rc=$?
      if (( rc == 0 )); then break; fi
      if (( rc != 75 )); then exit "$rc"; fi
    done
  fi
done
