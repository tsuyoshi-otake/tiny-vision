#!/usr/bin/env bash
# Arguments: trainset, completed round2 training directory, NEW work directory.
set -euo pipefail
if (( $# != 3 )); then
  echo "Usage: bash $0 TRAINSET ROUND2_RUN NEW_OUTPUT" >&2
  exit 2
fi
d=hl/large
train=$1
cache=$(realpath "$2")
mkdir "$3"
r=$(realpath "$3")
export OPENBLAS_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1
export OMP_NUM_THREADS=$(printenv OMP_NUM_THREADS || echo 6)
for f in train.patch train.npy dev.patch dev.npy quality.npy selected; do
  test -s "$cache/$f"
  ln -s "$cache/$f" "$r/$f"
done
g++ -O3 -march=native -fno-strict-aliasing -fPIC -shared -fopenmp "$d/learn.cpp" -o "$r/learn.so"
g++ -O3 -fopenmp -shared -fPIC "$d/policy.cpp" -o "$r/policy.so"
g++ -O3 -mavx2 -fopenmp -fPIC -shared -fno-strict-aliasing "$d/calibrate.cpp" -o "$r/calibrate.so"
python3 "$d/fit.py" "$train" "$r"
python3 "$d/edges.py" "$train" "$r"
python3 "$d/search.py" "$train" "$r"
python3 "$d/refine.py" "$train" "$r"
python3 "$d/windows.py" "$train" "$r"
python3 "$d/calibrate.py" "$train" "$r"
python3 "$d/export.py" "$r" "$r/winner.json" "$r"
for f in search.json selected.json winner.json consensus.json; do cmp "$r/$f" "$d/results/$f"; done
# Compare the measured configurations and counts; elapsed times will vary.
python3 - "$d/results/refine.json" "$r/refine.json" <<'PY'
import json, sys
def read(path):
    return [{k:v for k,v in row.items() if k!='scanMeanNs'} for row in json.load(open(path))]
assert read(sys.argv[1])==read(sys.argv[2])
PY
for f in model.bin config.h; do cmp "$r/$f" "$d/$f"; done
mkdir "$r/frozen"
cp "$d"/{detect.c,build.sh,forest.h,consensus.h} "$r/frozen/"
cp "$r"/{config.h,model.bin} "$r/frozen/"
sh "$r/frozen/build.sh"
cmp "$r/frozen/person" "$d/person"
cp hl/round2/check_dev.py "$r/frozen/"
PYTHONPATH="$PWD/hl" python3 "$r/frozen/check_dev.py" "$train" >"$r/development.json"
cmp "$r/development.json" "$d/results/development.json"
