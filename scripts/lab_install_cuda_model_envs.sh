#!/usr/bin/env bash
# Создать независимые окружения тяжёлых моделей из официального CUDA-индекса.
set -euo pipefail

cd "$(dirname "$0")/.."
index='https://download.pytorch.org/whl/cu128'
for model in pi3 vggt selavpr; do
  env_dir=".lab/envs/${model}-cuda"
  uv venv "$env_dir" --python 3.12
  uv pip install --python "$env_dir/bin/python" \
    'torch==2.10.0+cu128' 'torchvision==0.25.0+cu128' \
    'numpy<2' pillow opencv-python-headless huggingface-hub \
    safetensors einops psutil --extra-index-url "$index"
done
