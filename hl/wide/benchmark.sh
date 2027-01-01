#!/usr/bin/env bash
# Run from the repository root. Prepare FIXED/ and FRESH2/{data,labels.json}
# as described in hl/round2/REPLAY.md, plus baseline.cjs and compare.cjs
# outputs at EXP2/{base,new,newhl/{fixed,fresh}}. Prepare 100KB compare.cjs
# results at EXP3/{fixed,fresh} before starting the second pass.
#
# Full clean replay (no historical log required):
# bash hl/wide/benchmark.sh ../data ../fresh2 ../exp2 ../exp3 reference
# bash hl/wide/benchmark.sh ../data ../fresh2 ../exp2 ../exp3 native
# Additional 200-image live comparison (independent of the two main passes):
# bash hl/wide/benchmark.sh - ../fresh3 - ../exp3 third
# Supply EXP3/third/{base,small,wide} for this command. The three runners
# share identical RGBA, cycle through all six possible orders and restart
# after 25 images to bound peak memory. Each restart adds one untimed warmup.
#
# Resume an interrupted run with exactly the same command and inputs.
#
# To continue the original interrupted round 2 measurement, append its
# ../exp2/bench.log as a sixth argument to the reference command. Only
# that exact log is accepted. It contains 631 completed photo timings
# emitted after both output checks, then an incomplete final invocation.
# All reference rows are pinned to CPUs 0 through 7. Each new process
# warms each detector once on its first unmeasured frame, outside timing.
#
# Each pass writes SHA-256 chained checkpoints to EXP3/bench/NAME/,
# progress JSONL to stdout and EXP3/bench/NAME.json upon completion.
# The native pass also writes EXP3/bench/summary.json. Native compares
# the two integer detectors directly. Its ratio to the v26.2 pool uses
# equal inputs in separate passes and is not an interleaved measurement.
set -euo pipefail
if (( $# < 5 || $# > 6 )); then
  echo "Usage: bash $0 FIXED FRESH2 EXP2 EXP3 reference|native|third [round2.log]" >&2
  exit 2
fi
case "$5" in
  reference) ;;
  native|third) [[ $# == 5 ]] || exit 2 ;;
  *) echo "Unknown stage $5" >&2; exit 2 ;;
esac
mkdir -p "$4/bench"
exec 9>"$4/bench/$5.lock"
flock -n 9 || { echo "Another $5 measurement is running" >&2; exit 1; }
while true; do
  rc=0
  taskset -c 0-7 node hl/wide/pool.cjs "$@" || rc=$?
  if (( rc != 75 )); then exit "$rc"; fi
done
