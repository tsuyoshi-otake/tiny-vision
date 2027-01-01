#!/usr/bin/env bash
# Process each data source in a fixed order. Logs include the cross-fit hashes.
set -euo pipefail
t=${1:?cache directory}
out=${2:?new output directory}
d=$(dirname "$0")
mkdir "$out"
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
for aux in 0 1; do
 pids=()
 for key in pooled matched shared noProbe; do
  python -B "$d/train.py" "$t" "$out" "$aux" "$key" >"$out/$key-$aux.json" &
  pids+=("$!")
 done
 for pid in "${pids[@]}"; do wait "$pid"; done
done
python -B - "$out" <<'PY'
import json
from pathlib import Path
import sys
folder = Path(sys.argv[1])
out = [json.loads((folder/f'{mode}-{a}.json').read_text())
       for a in (0,1) for mode in ('pooled','matched','shared','noProbe')]
print(json.dumps(out, indent=2))
PY
