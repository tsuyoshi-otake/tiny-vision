#!/usr/bin/env bash
# Run at the repository root after freezing both executables.
# bash hl/round2/bench.sh ../data ../fresh2 ../exp2 [all|detect|pool|summary]
#
# FIXED/ contains val8 and check8 JPEGs. FRESH/ has data/, labels.json and
# fresh.csv. OUT/base and OUT/new must already contain v26.2 predictions from
# hl/baseline.cjs for those same JPEGs. To build these once on CPUs 0–3:
#   for i in 0 1 2 3; do taskset -c "$i" node hl/baseline.cjs ../data ../exp2/base "$i" 4 & done; wait
#   for i in 0 1 2 3; do taskset -c "$i" node hl/baseline.cjs ../fresh2/data ../exp2/new "$i" 4 ../fresh2/labels.json & done; wait
#
# detect   4 pinned processes per experiment. Each writes only its own lane.
#          OUT/{old,newhl}/{fixed,fresh}/ has boxes, timings and totals.json.
# pool     Sequential paired measurements over all 700 images, persistent
#          v26.2 pool (up to 8 lanes) and round 2 executable. OUT/pool.json.
# summary  Independent IoU and timing audit. Writes OUT/results/summary.json
#          and OUT/results/per-image.csv. Rerun after pool for paired times.
# all      Run the three stages in order. Reuse no existing measurement files.
set -euo pipefail
if (( $# < 3 || $# > 4 )); then
  echo "Usage: bash $0 FIXED FRESH OUT [all|detect|pool|summary]" >&2
  exit 2
fi
fixed=$1
fresh=$2
out=$3
mode=${4:-all}
case $mode in
  all|detect|pool|summary) ;;
  *) echo "Unknown mode $mode" >&2; exit 2 ;;
esac
for item in hl/compare.cjs hl/person hl/round2/person "$fresh/labels.json" "$fresh/fresh.csv" "$out/base" "$out/new"; do
  [[ -e "$item" ]] || { echo "Missing $item" >&2; exit 1; }
done

# Use the first 8 CPUs permitted by the current affinity mask. On machines
# with fewer CPUs, pin the four independent lanes round-robin.
if [[ $mode != summary ]]; then
  cpu_list=$(python3 -c 'import os; print(*sorted(os.sched_getaffinity(0))[:8])')
  read -r -a cpus <<<"$cpu_list"
  pool_cpus=${cpu_list// /,}
  [[ -x hl/person && -x hl/round2/person ]] || { echo "Both detectors must be executable" >&2; exit 1; }
fi

run_lanes() {
  local i pid failed=0
  local -a pids=()
  for i in 0 1 2 3; do
    PART=$i SUM=0 N=4 taskset -c "${cpus[i % ${#cpus[@]}]}" node hl/compare.cjs "$@" &
    pids+=("$!")
  done
  for pid in "${pids[@]}"; do wait "$pid" || failed=1; done
  (( failed == 0 )) || return 1
  PART=0 SUM=1 N=4 node hl/compare.cjs "$@"
}

if [[ $mode == all || $mode == detect ]]; then
  for item in "$out/old" "$out/newhl" "$out/pool.json"; do
    [[ ! -e "$item" ]] || { echo "Already measured: $item. Use a new OUT." >&2; exit 1; }
  done
  stage=$(mktemp -d "$out/.compare.XXXXXXXX")
  export RUN_ID=${stage##*/}
  for name in old newhl; do
    exe=hl/person
    if [[ $name == newhl ]]; then exe=hl/round2/person; fi
    run_lanes "$exe" "$fixed" "$out/base" "$stage/$name/fixed"
    run_lanes "$exe" "$fresh/data" "$out/new" "$stage/$name/fresh" "$fresh/labels.json"
  done
  mv "$stage/old" "$stage/newhl" "$out/"
  rmdir "$stage"
fi

if [[ $mode == all || $mode == pool ]]; then
  [[ ! -e "$out/pool.json" ]] || { echo "Already measured: $out/pool.json" >&2; exit 1; }
  tmp=$(mktemp "$out/.pool.XXXXXXXX")
  STRIDE=1 taskset -c "$pool_cpus" node hl/parallel.cjs hl/round2/person \
    "$fixed" "$out/base" "$out/newhl/fixed" \
    "$fresh/data" "$out/new" "$out/newhl/fresh" "$fresh/labels.json" > "$tmp"
  mv "$tmp" "$out/pool.json"
fi

if [[ $mode == all || $mode == summary ]]; then
  python3 -B hl/round2/summarize.py "$fresh" "$out"
fi
