#!/usr/bin/env bash
# Run from the repository root. Previous results default to ../exp6.
# bash hl/expand/benchmark.sh ../data ../fresh7 ../exp7 prepare
# bash hl/expand/benchmark.sh ../data ../fresh7 ../exp7 fixed
# bash hl/expand/benchmark.sh ../data ../fresh7 ../exp7 fresh
# bash hl/expand/benchmark.sh ../data ../fresh7 ../exp7 spot
# python3 -B hl/expand/report.py ../exp7 hl/expand/results
#
# "prepare" only verifies inputs, without running a detector. "measure" runs
# the three stages. "all" does both. Repeat the same stage to resume.
# The fresh v26.2 records come from the live pool during the timed run.
# EXP6 may point to any compatible prior replay. Its files are read-only.
set -euo pipefail
usage() {
  echo "Usage: bash $0 [FIXED FRESH7 [OUT [all|prepare|measure|fixed|fresh|spot]]]" >&2
  exit 2
}
(( $# <= 4 )) || usage
if (( $# == 1 )); then
  mode=$1
  fixed=../data
  fresh=../fresh7
  out=../exp7
else
  fixed=${1:-../data}
  fresh=${2:-../fresh7}
  out=${3:-../exp7}
  mode=${4:-all}
fi
case $mode in all|prepare|measure|fixed|fresh|spot) ;; *) usage ;; esac
prior=${EXP6:-../exp6}
mkdir -p "$out"/{fixed,fresh,bench}
exec 9>"$out/bench/expand.lock"
flock -n 9 || { echo "Another benchmark is active" >&2; exit 1; }
link_input() {
  local src=$1 dst=$2
  if [[ ! -e $dst ]]; then
    [[ -d $src ]] || { echo "Missing input $src" >&2; exit 1; }
    ln -s "$(realpath "$src")" "$dst"
  fi
  [[ -d $dst ]] || { echo "Not a directory $dst" >&2; exit 1; }
}
if [[ $mode != fresh ]]; then
  link_input "$prior/fixed/base" "$out/fixed/base"
  link_input "$prior/fixed/refined" "$out/fixed/round6"
fi
if [[ $mode == prepare || $mode == all ]]; then
  for stage in fixed fresh; do
    taskset -c "${PREP_CPUS:-6-8}" node hl/expand/benchmark.cjs "$fixed" "$fresh" "$out" "$stage" verify
  done
fi
for stage in fixed fresh spot; do
  if [[ $mode == all || $mode == measure || $mode == "$stage" ]]; then
    while true; do
      rc=0
      taskset -c 0-7 node hl/expand/benchmark.cjs "$fixed" "$fresh" "$out" "$stage" || rc=$?
      if (( rc == 0 )); then break; fi
      if (( rc != 75 )); then exit "$rc"; fi
    done
  fi
done
