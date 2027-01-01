#!/usr/bin/env bash
# Run at the repository root. Arguments: trainset, round 1 sample cache, new output.
set -euo pipefail
if (( $# != 3 )); then
  echo "Usage: bash $0 TRAINSET MINED_SAMPLES NEW_OUTPUT" >&2
  exit 2
fi
export PYTHONDONTWRITEBYTECODE=1 OPENBLAS_NUM_THREADS=1
export OMP_NUM_THREADS=$(printenv OMP_NUM_THREADS || echo 7)
d=hl/round2
train=$1
mined=$2
mkdir "$3"
r=$(realpath "$3")
compile=(g++ -O3 -march=native -fno-strict-aliasing -fPIC -shared)
"${compile[@]}" hl/mine.cpp -o "$r/miner.so"
"${compile[@]}" "$d/patches.cpp" -o "$r/patches.so"
"${compile[@]}" -fopenmp "$d/learn.cpp" -o "$r/learn.so"
g++ -O3 -fopenmp -fPIC -shared "$d/policy.cpp" -o "$r/policy.so"
if [[ ! -d "$mined" ]]; then
  python3 hl/train.py "$train" "$mined" --lib "$r/miner.so"
fi
for i in 0 1 2; do test -s "$mined/samples$i.npz"; done
python3 "$d/front.py" "$train" "$mined" "$r" "$r/miner.so"
python3 "$d/patches.py" "$train" "$r"
python3 "$d/boost.py" "$train" "$r"
python3 "$d/shape.py" "$r"
python3 "$d/search.py" "$train" "$r" 26
python3 "$d/refine.py" "$train" "$r"
python3 "$d/emit.py" "$r" best "$r"
for f in config.h model.h; do cmp "$d/$f" "$r/$f"; done
for f in front.json boost_grid.json search.json scales.json selected.json; do
  cmp "$d/results/$f" "$r/$f"
done
cmp "$r/scale-166-215/person" "$d/person"
"${compile[@]}" "$d/trace.cpp" -o "$r/trace.so"
python3 "$d/trace.py" "$train" "$r/trace.so" >"$r/trace.json"
cmp "$r/trace.json" "$d/results/trace.json"
if [[ ${REPLAY_SINGLE:-0} == 1 ]]; then
  s="$r/single"
  mkdir "$s"
  ln -s "$r"/{train.patch,train.npy,dev.patch,dev.npy,policy.so,shape.npy} "$s/"
  "${compile[@]}" -fopenmp -DSINGLE_CELL "$d/learn.cpp" -o "$s/learn.so"
  python3 "$d/boost.py" "$train" "$s"
  python3 "$d/search.py" "$train" "$s" 30 6
  mv "$s/search.json" "$s/initial-search.json"
  cmp "$s/initial-search.json" "$d/results/initial-search.json"
  python3 "$d/search.py" "$train" "$s" 30
  cmp "$s/search.json" "$d/results/single-cell-search.json"
fi
