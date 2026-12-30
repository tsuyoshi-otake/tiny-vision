#!/bin/bash
set -eu
export T6=${T6:-/mnt/t7/q}
BASE=${BASE:-$T6}
for n in 2 4;do
 POST_BIN="$BASE/patch$n.bin" CACHE7="$T6/p$n.json" node train/sweep.cjs >"$T6/p$n.log" &
done
wait
for n in 2 4;do
 echo "Net $n"
 sort -k3nr "$T6/p$n.log"|sed -n "1,4p"
 sort -k4nr "$T6/p$n.log"|sed -n "1,2p"
done
