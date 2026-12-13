#!/usr/bin/env bash
set -euo pipefail
source scripts/room/env.sh
mkdir -p "$U"
g++ -std=c++17 -O3 -fPIC -shared "$H/paint.cpp" -o "$U/paint.so"
