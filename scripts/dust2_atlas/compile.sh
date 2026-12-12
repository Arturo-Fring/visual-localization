#!/usr/bin/env bash
set -eu
source scripts/dust2_atlas/env.sh
export CUDA_HOME=$PWD/$B/cuda/nvidia/cu13
export PATH="$CUDA_HOME/bin:$PWD/$B/deps/bin:$PATH"
if [[ ! -e "$CUDA_HOME/lib/libcudart.so" ]]; then ln -s libcudart.so.13 "$CUDA_HOME/lib/libcudart.so"; fi
"$U/mast3r/.venv/bin/python" "$T/compile.py"
