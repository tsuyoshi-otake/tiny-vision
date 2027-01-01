#!/bin/sh
set -eu
cd "$(dirname "$0")"
d=$(mktemp -d)
trap 'rm -rf "$d"' EXIT
set -- -std=c++20 -O3 -fPIC -fvisibility=hidden -fno-strict-aliasing -ffp-contract=off -fno-fast-math -fno-exceptions -fno-rtti -Wno-psabi
"${CXX:-g++}" "$@" -c -mavx512f -DKERNEL=scan512 conv.cpp -o "$d/wide.o"
"${CXX:-g++}" "$@" -c -mavx2 -DKERNEL=scan256 conv.cpp -o "$d/base.o"
"${CXX:-g++}" "$@" -I/usr/include/node -shared -Wl,-z,relro,-z,now -s addon.cpp "$d/base.o" "$d/wide.o" -o "$d/conv.node"
install -m 644 "$d/conv.node" ./conv.node
node -e "const fn=require('./conv.node');console.log('Local backend:',fn.name||'WASM fallback')"
