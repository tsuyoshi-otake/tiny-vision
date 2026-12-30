#!/bin/bash
set -eu
export T7=${T7:-/mnt/t7}
export T5="$T7/fixed" THREADS=3 ADD=densetrain7nc-0 MALLOC_ARENA_MAX=2
LR=.0025 QAT=0 python -u train/pair.py a 9 f13
python -u train/pair.py n 10 a9
THREADS=1 python train/packpair.py n10
