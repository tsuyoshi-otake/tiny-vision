#!/usr/bin/env bash
# Build the optional fine-tuned CNN with the same compiler flags as round six.
set -euo pipefail
d=$(realpath "$1")
mkdir -p "$d/bin"
cp hl/refine/{verify.c,descriptor.h,build.sh} "$d/bin/"
cp hl/hl.ld "$d/"
cp "$d/cnn.f16" "$d/bin/"
sh "$d/bin/build.sh"
