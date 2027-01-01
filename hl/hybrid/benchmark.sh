#!/usr/bin/env bash
# From the repository root:
# PREP_CPUS=6,7,8 bash hl/hybrid/benchmark.sh ../data ../fresh4 ../fresh5 ../exp5 prepare
# bash hl/hybrid/benchmark.sh ../data ../fresh4 ../fresh5 ../exp5 measure
#
# FIXED contains 500 JPEGs. FRESH4 and FRESH5 contain data/, labels.json
# and fresh.csv. OUT/{fixed,fresh,unseen}/base may be reused from compatible
# runs of hl/baseline.cjs. The prepare stage verifies all cached frames.
# Run 'measure' after freezing hybrid.cjs and the detector executables.
# The default 'all' runs both stages. To resume one interrupted measurement,
# repeat with the same paths and fixed, fresh or unseen as the last argument.
#
# OUT/{fixed,fresh,unseen}/hybrid/*.json holds the candidate's outputs.
# OUT/bench/{fixed,fresh,unseen}.json holds per-image timing and hash records.
# For the first two sets the v26.2 worker-pool timings are from the previous
# study; on unseen images the two detectors are measured in alternating order.
# Timed runs require CPUs 0 through 7. Use Linux, Node.js 24 and sharp 0.35.6.
set -euo pipefail
if (( $# < 4 || $# > 5 )); then
  echo "Usage: bash $0 FIXED FRESH4 FRESH5 OUT [all|prepare|measure|fixed|fresh|unseen]" >&2
  exit 2
fi
fixed=$1
fresh=$2
unseen=$3
out=$4
mode=${5:-all}
case $mode in
  all|prepare|measure|fixed|fresh|unseen) ;;
  *) echo "Unknown mode $mode" >&2; exit 2 ;;
esac
mkdir -p "$out"/{fixed,fresh,unseen,bench}
exec 9>"$out/bench/hybrid.lock"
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
  baseline_lanes "$unseen/data" "$out/unseen/base" "$unseen/labels.json"
  for split in fixed fresh unseen; do
    taskset -c "${cpus[0]}" node hl/hybrid/benchmark.cjs "$fixed" "$fresh" "$unseen" "$out" "$split" verify
  done
fi

for split in fixed fresh unseen; do
  if [[ $mode == all || $mode == measure || $mode == "$split" ]]; then
    while true; do
      rc=0
      taskset -c 0-7 node hl/hybrid/benchmark.cjs "$fixed" "$fresh" "$unseen" "$out" "$split" \
        >> "$out/bench/$split.jsonl" || rc=$?
      if (( rc == 0 )); then break; fi
      if (( rc != 75 )); then exit "$rc"; fi
    done
  fi
done
