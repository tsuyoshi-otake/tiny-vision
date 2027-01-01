#!/usr/bin/env bash
# Run only after the timed batches, report.py and control.cjs.
set -euo pipefail
lanes=${LANES:-6}
(( lanes >= 1 ))
pids=()
for ((i=0;i<lanes;i++)); do
  node hl/hybrid/ablate.cjs "$1" "$2" "$3" "$4" "$i" "$lanes" &
  pids+=("$!")
done
failed=0
for pid in "${pids[@]}"; do wait "$pid" || failed=1; done
(( ! failed ))
python3 -B hl/hybrid/ablate.py "$4" "$5"
