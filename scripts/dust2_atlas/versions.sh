#!/usr/bin/env bash
set -eu
source scripts/dust2_atlas/env.sh
for repo in .lab/sources/{Pi3,VGGT,VGGT_SPARK,VGGT-SLAM,depth-anything-3,MASt3R-SLAM,lietorch,eigen,XFeat} "$U"/{map-anything,mast3r}; do
    echo "$(basename "$repo")" "$(git -C "$repo" rev-parse HEAD)"
done
for python_bin in "$P" "$C" "$G" "$V" "$R/python" "$U"/{map-anything,mast3r}/.venv/bin/python; do
    echo "$(basename "$(dirname "$(dirname "$python_bin")")") / $(basename "$(dirname "$(dirname "$(dirname "$python_bin")")")")"
    "$python_bin" -c 'import sys,importlib.metadata as m;print(sys.version.split()[0], sorted(set(d.name+"=="+d.version for d in m.distributions() if d.name.lower() in {"numpy","torch","torchvision","scipy","opencv-python","opencv-python-headless","rerun-sdk","pycolmap","safetensors","huggingface-hub","transformers","einops","xformers","timm","triton","moderngl","pillow"})))'
done
sha256sum .lab/weights/{69972d*,d15bf*} .lab/sources/XFeat/weights/xfeat.pt .lab/downloads/depth-anything-3-small/model.safetensors "$U"/weights/{mast3r,mapanything-v1}/model.safetensors | sed "s|$HOME/|~/|g"
