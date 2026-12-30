#!/bin/bash
set -eu
export VIEWS="$T7/$1"
export DETECTOR="$2"
mkdir -p "$VIEWS"
for i in 0 1 2 3;do
 (if [ ! -s "$VIEWS/views$i.json" ];then node --max-old-space-size=112 train/views.cjs "$i" 4 >"$VIEWS/progress$i" 2>&1;fi) &
 if [ $((i%2)) = 1 ];then wait;fi
done
wait
T7="$VIEWS" node train/tuneviews.cjs > "$VIEWS/phase.log"
for n in 1 2 3; do grep "^$n " "$VIEWS/phase.log"|sort -k6nr|sed -n '1,2p';done
