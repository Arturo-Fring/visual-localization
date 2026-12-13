#!/usr/bin/env bash
# Зависимости отдельного опыта с нейросетевым стерео остаются внутри .lab.
set -euo pipefail
source scripts/room/env.sh
mkdir -p "$U"
rev=c71bfc0e017e140d41453d7da632cd5dd6208171
base=https://huggingface.co/nvidia/c-fast-foundationstereo/resolve
if [[ ! -s "$U/ffs.onnx" ]];then
    curl -Lf --retry 3 "$base/$rev/onnx/c_fast_foundationstereo_bp2_dynbatch_dynhw.onnx" -o "$U/ffs.onnx.part"
    mv "$U/ffs.onnx.part" "$U/ffs.onnx"
fi
echo "2c79bbb274dc0aef687a8732b987077e9e3aa26ff9dd653141cda48c57dad5d3  $U/ffs.onnx" | sha256sum -c
if [[ ! -d "$U/ort/onnxruntime" ]]; then
    uv pip install --python "$G" --target "$U/ort" --no-deps onnxruntime-gpu==1.22.0
fi
