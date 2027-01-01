#!/usr/bin/env bash
# Build a host-specific Node-API module. No weight data is compiled in.
set -euo pipefail
cd "$(dirname "$0")"
"${CXX:-g++}" -std=c++17 -fPIC -O3 -march=native -shared -fno-math-errno native.cpp -o native.node
