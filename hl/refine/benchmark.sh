#!/usr/bin/env bash
# From the repository root, using FIXED/ JPEGs and FRESH6/{data,labels.json,fresh.csv}.
# PREP_CPUS=6,7,8 bash hl/refine/benchmark.sh ../data ../fresh6 ../exp6 prepare
# bash hl/refine/benchmark.sh ../data ../fresh6 ../exp6 measure
#
# OUT/{fixed,fresh}/base can contain cached hl/baseline.cjs records. Optionally
# symlink OUT/fixed/ablation to a prior hl/hybrid/ablate.cjs fixed result set
# for direct per-image comparisons. The prior aggregate SHA-256 of all 500
# local outputs is always checked, even without these optional cache files.
#
# Production times for fixed come from hl/large/results/fixed.json, a separate
# run. The two local models are directly paired on all 500. On fresh the three
# are timed together, including the production pool. The supplemental spot
# stage times the first 50 fixed photos live and verifies saved predictions.
# Resume after interruption with the same paths and the same mode.
#
# OUT/{fixed,fresh}/{base,local,refined}/ contains per-frame JSON output.
# OUT/bench/{fixed,fresh,spot}.json contains complete timing and hash records.
# A new process warms each detector once on its first frame before timing.
set -euo pipefail
if (( $# < 3 || $# > 4 )); then
  echo "Usage: bash $0 FIXED FRESH6 OUT [all|prepare|measure|fixed|fresh|spot]" >&2
  exit 2
fi
fixed=$1
fresh=$2
out=$3
mode=${4:-all}
case $mode in
  all|prepare|measure|fixed|fresh|spot) ;;
  *) echo "Unknown stage $mode" >&2; exit 2 ;;
esac
mkdir -p "$out"/{fixed,fresh,bench}
exec 9>"$out/bench/refine.lock"
flock -n 9 || { echo "Another run is active" >&2; exit 1; }
IFS=, read -ra cpus <<<"${PREP_CPUS:-0,1,2}"
lanes=${#cpus[@]}
(( lanes > 0 ))

baseline_lanes() {
  local i pid failed=0
  local -a pids=()
  for (( i=0; i<lanes; i++ )); do
    taskset -c "${cpus[i]}" node hl/baseline.cjs "$1" "$2" "$i" "$lanes" "${@:3}" &
    pids+=("$!")
  done
  for pid in "${pids[@]}"; do wait "$pid" || failed=1; done
  return "$failed"
}

if [[ $mode == all || $mode == prepare ]]; then
  baseline_lanes "$fixed" "$out/fixed/base"
  baseline_lanes "$fresh/data" "$out/fresh/base" "$fresh/labels.json"
  for split in fixed fresh; do
    taskset -c "${cpus[0]}" node hl/refine/benchmark.cjs "$fixed" "$fresh" "$out" "$split" verify
  done
fi

for split in fixed fresh spot; do
  if [[ $mode == all || $mode == measure || $mode == "$split" ]]; then
    while true; do
      rc=0
      taskset -c 0-7 node hl/refine/benchmark.cjs "$fixed" "$fresh" "$out" "$split" \
        >> "$out/bench/$split.jsonl" || rc=$?
      if (( rc == 0 )); then break; fi
      if (( rc != 75 )); then exit "$rc"; fi
    done
  fi
done
