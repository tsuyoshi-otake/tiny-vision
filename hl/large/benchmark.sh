#!/usr/bin/env bash
# Run from repo root after preparing both JPEG sets. The preparation and
# accuracy stages can use their own CPU list (e.g. PREP_CPUS=6,7,8). The
# paired measurements run the detectors sequentially on CPUs 0 through 7.
#
# bash hl/large/benchmark.sh ../data ../fresh4 ../exp4 [MODE]
#
# prepare   Create OUT/{fixed,fresh}/{base,tiny,wide}. Existing predictions
#           from the same releases can be reused. Timing verifies all matches.
# detect    Also build OUT/{fixed,fresh}/large after freezing this executable.
# fixed     Time only the three native models. Read the archived v26.2
#           timings for these 500 identical frames from hl/wide/results/.
# fresh     Live four-way timing on the new 200 photos. One untimed warmup
#           per model per process. New processes every 25 images.
# all       Default, run these stages in order. Rerun the same command with
#           unchanged artifacts to resume a measurement. JSON reports in
#           OUT/bench/fixed.json and OUT/bench/fresh.json, individual SHA-256
#           checkpoints in the corresponding directories without .json.
set -euo pipefail
if (( $# < 3 || $# > 4 )); then
  echo "Usage: bash $0 FIXED FRESH4 OUT [prepare|detect|fixed|fresh|all]" >&2
  exit 2
fi
fixed=$1
fresh=$2
out=$3
mode=${4:-all}
case "$mode" in
  all|prepare|detect|fixed|fresh) ;;
  *) echo "Unknown mode $mode" >&2; exit 2 ;;
esac
mkdir -p "$out"/{fixed,fresh,bench}
exec 9>"$out/bench/.lock"
flock -n 9 || { echo "Another benchmark is active" >&2; exit 1; }
IFS=, read -ra cpus <<<"${PREP_CPUS:-0,1,2}"
lanes=${#cpus[@]}
(( lanes > 0 ))

# Pin one process per CPU. Non-overlapping lanes cover every image once.
run_prediction_lanes() {
  local i pid failed=0
  local -a pids=()
  for (( i=0; i<lanes; i++ )); do
    if [[ $1 == base ]]; then
      taskset -c "${cpus[i]}" node hl/baseline.cjs "$2" "$3" "$i" "$lanes" "${@:4}" &
    else
      PART=$i SUM=0 N=$lanes taskset -c "${cpus[i]}" node hl/compare.cjs "${@:2}" &
    fi
    pids+=("$!")
  done
  for pid in "${pids[@]}"; do wait "$pid" || failed=1; done
  (( failed == 0 )) || return 1
  if [[ $1 == compare ]]; then
    PART=0 SUM=1 N=$lanes taskset -c "${cpus[0]}" node hl/compare.cjs "${@:2}"
  fi
}

score_detector() {
  local name=$1 exe=$2 folder tmp
  folder="$out/$split/$name"
  if [[ -f "$folder/totals.json" ]]; then
    echo "Reusing $folder" >&2
    return
  fi
  [[ ! -e $folder ]] || { echo "Incomplete directory $folder" >&2; exit 1; }
  tmp=$(mktemp -d "$out/$split/.$name.XXXXXXXX")
  run_prediction_lanes compare "$exe" "$images" "$out/$split/base" "$tmp" "${labels[@]}"
  mv "$tmp" "$folder"
}

for split in fixed fresh; do
  if [[ $split == fixed ]]; then
    images=$fixed
    labels=()
  else
    images="$fresh/data"
    labels=("$fresh/labels.json")
  fi
  if [[ $mode == all || $mode == prepare ]]; then
    run_prediction_lanes base "$images" "$out/$split/base" "${labels[@]}"
    score_detector tiny hl/round2/person
    score_detector wide hl/wide/person
  fi
  if [[ $mode == all || $mode == detect ]]; then
    score_detector large hl/large/person
  fi
done

for split in fixed fresh; do
  if [[ $mode == all || $mode == "$split" ]]; then
    while true; do
      rc=0
      taskset -c 0-7 node hl/large/pool.cjs "$fixed" "$fresh" "$out" "$split" \
        >> "$out/bench/$split.jsonl" || rc=$?
      if (( rc == 0 )); then break; fi
      if (( rc != 75 )); then exit "$rc"; fi
    done
  fi
done
