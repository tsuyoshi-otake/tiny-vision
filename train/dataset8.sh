#!/bin/bash
set -eu
for k in "$@";do
 if [ "$k" != train8nc ]; then
  for j in 0 1 2;do while [ ! -f "$T6/$k-$j.done" ]; do sleep 1;done;done
 fi
 node train/crop8.cjs "$k"
 python train/lab8.py "part-$k"
done
