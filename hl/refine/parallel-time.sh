#!/usr/bin/env bash
# First complete benchmark.sh measure. This follow-up preserves all of its
# outputs and aborts on any differing detection. Run from the repository root:
# bash hl/refine/parallel-time.sh ../data ../fresh6 ../exp6 [all|fixed|fresh|spot]
# Resume after interruption with the same arguments. Reports and hash-chained
# checkpoints are in OUT/parallel/. Stage order matches the original benchmark.
set -euo pipefail
if (( $# < 3 || $# > 4 )); then
  echo "Usage: bash $0 FIXED FRESH6 OUT [all|fixed|fresh|spot]" >&2
  exit 2
fi
mode=${4:-all}
case $mode in all|fixed|fresh|spot) ;; *) exit 2 ;; esac
mkdir -p "$3/parallel"
exec 9>"$3/parallel/.lock"
flock -n 9 || { echo "Another timing run is active" >&2; exit 1; }
for stage in fixed fresh spot; do
  if [[ $mode == all || $mode == "$stage" ]]; then
    while true; do
      rc=0
      taskset -c 0-7 node hl/refine/parallel-time.cjs "$1" "$2" "$3" "$stage" || rc=$?
      if (( rc == 0 )); then break; fi
      if (( rc != 75 )); then exit "$rc"; fi
    done
  fi
done
