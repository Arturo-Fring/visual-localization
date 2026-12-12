#!/usr/bin/env bash
# Дополнения к существующему стенду Motion и model-lab. Системные пакеты не меняются.
set -euo pipefail
source scripts/dust2_atlas/env.sh
mkdir -p "$B" .lab/sources
acquire() {
    local dir=".lab/sources/$1" revision
    revision=$(awk -v k="$1" '$1==k { print $2 }' docs/lab_evidence/dust2-atlas/versions.txt)
    if [[ ! -e $dir ]]; then
        git clone --no-checkout --filter=blob:none "$2" "$dir"
        git -C "$dir" checkout --detach "$revision"
    fi
    [[ "$(git -C "$dir" rev-parse HEAD)" == "$revision" ]] || { echo "Проверьте ревизию $dir"; exit 1; }
}
acquire VGGT-SLAM https://github.com/MIT-SPARK/VGGT-SLAM.git
acquire VGGT_SPARK https://github.com/MIT-SPARK/VGGT_SPARK.git
acquire MASt3R-SLAM https://github.com/rmurai0610/MASt3R-SLAM.git
acquire lietorch https://github.com/princeton-vl/lietorch.git
acquire eigen https://gitlab.com/libeigen/eigen.git
acquire VGGT https://github.com/facebookresearch/vggt.git
acquire depth-anything-3 https://github.com/ByteDance-Seed/Depth-Anything-3.git
M="$U/mast3r/.venv/bin/python"
uv pip install --python "$G" --target "$B/lib" --no-deps --prerelease=allow gtsam-develop==4.3.2.dev202612120653
uv pip install --python "$G" --target "$B/deps" --no-deps ninja==1.13.2 natsort==8.4.0 plyfile==1.1.5 termcolor==3.4.0
uv pip install --python "$G" --target "$B/cuda" nvidia-{cuda-nvcc,cuda-runtime,cuda-cccl,cuda-crt,nvvm}==13.2.86
uv pip install --python "$M" --target "$B/msdeps" --no-deps .lab/sources/MASt3R-SLAM/thirdparty/mast3r/asmk faiss-cpu==1.16.1 pyaml==26.7.0
bash "$T/compile.sh"
