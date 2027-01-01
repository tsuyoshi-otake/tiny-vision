#!/usr/bin/env bash
# Rebuild on the inference host. The module contains no learned coefficients.
set -euo pipefail
cd "$(dirname "$0")"
"${CXX:-g++}" -std=c++17 -fPIC -O3 -march=native -shared -fno-math-errno native.cpp -o native.node
