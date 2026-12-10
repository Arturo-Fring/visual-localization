#!/usr/bin/env bash
# Установить только зависимости CosPlace/XFeat в отдельный CPU-профиль.
set -euo pipefail
repo_dir="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$repo_dir"
upstream="$repo_dir/.lab/upstream"
work="$repo_dir/.lab/litevloc"
cpu_env="$repo_dir/.lab/envs/litevloc"
wheel_sources=( "$repo_dir/.lab/envs/local-matching/lib/python3.12/site-packages"
                "$repo_dir/.lab/envs/cpu-geometry/lib/python3.12/site-packages" )
for directory in "${wheel_sources[@]}"; do
  [[ -d "$directory" ]] || { echo "Требуется существующее CPU-окружение $directory" >&2; exit 1; }
done

checkout() {
  local name="$1" source="$2" commit="$3" folder
  folder="$upstream/$name"
  if [[ ! -e "$folder/.git" ]]; then
    git init -q "$folder"
    git -C "$folder" fetch --depth 1 "https://github.com/$source.git" "$commit"
    git -C "$folder" checkout --detach FETCH_HEAD
  fi
  [[ "$(git -C "$folder" rev-parse HEAD)" == "$commit" ]] || {
    echo "Другая ревизия в $folder" >&2
    exit 1
  }
}

apply_local_patch() {
  local folder="$1" patch="$2"
  if ! git -C "$folder" apply --unidiff-zero --reverse --check "$patch" 2>/dev/null; then
    git -C "$folder" apply --unidiff-zero "$patch"
  fi
}

checkout litevloc_code RPL-CS-UCL/litevloc_code 97b1a98a442a493c841a4a4effaa5c278575e14a
checkout OpenNavMap RPL-CS-UCL/OpenNavMap 66a106832b121834662550a650389712f40aebde
checkout VPR-methods-evaluation gogojjh/VPR-methods-evaluation 11830386b49557a8f3317c899af7e9bd07bec7c5
checkout vismatch gogojjh/vismatch 46b1a6f07e1f458e628e749756f61421e43d4582
checkout CosPlace gmberton/CosPlace 52b56e95ea62245281281f3bafd7b9390d19a0fd
git -C "$upstream/vismatch" submodule update --init --depth 1 vismatch/third_party/accelerated_features
apply_local_patch "$upstream/VPR-methods-evaluation" "$repo_dir/configs/litevloc/cosplace-only.patch"
apply_local_patch "$upstream/litevloc_code" "$repo_dir/configs/litevloc/record-candidate-ids.patch"

if [[ ! -x "$cpu_env/bin/python" ]]; then
  uv venv --python 3.12 "$cpu_env"
fi
uv pip install --python "$cpu_env/bin/python" -r configs/litevloc/cpu-requirements.txt
printf '%s\n' "${wheel_sources[@]}" > "$cpu_env/lib/python3.12/site-packages/lab-cpu.pth"
mkdir -p "$work/torch/hub/checkpoints" "$work/weights"
ln -sfn "$upstream/CosPlace" "$work/torch/hub/gmberton_cosplace_main"

weight="$work/weights/ResNet18_256_cosplace.pth"
if [[ ! -f "$weight" ]]; then
  curl -fsSL --max-filesize 50000000 \
    'https://github.com/gmberton/CosPlace/releases/download/v1.0/ResNet18_256_cosplace.pth' \
    -o "$weight.part"
  mv "$weight.part" "$weight"
fi
printf '%s  %s\n' 'b508d209d652d8fb7cc8ce8f5d8152e62552fb61ec743367353ea69318841b15' "$weight" | sha256sum -c
ln -sfn "$weight" "$work/torch/hub/checkpoints/ResNet18_256_cosplace.pth"

HF_HOME="$work/hf" HF_HUB_DISABLE_XET=1 "$cpu_env/bin/python" - <<'PY'
import hashlib
from pathlib import Path
from huggingface_hub import hf_hub_download

weight = Path(hf_hub_download("vismatch/xfeat", "xfeat.pt",
                             revision="b9577e013504121f6ff7808efa2e0f1b171d7b46"))
with weight.open("rb") as stream:
    digest = hashlib.file_digest(stream, "sha256").hexdigest()
if digest != "0f5187fd7bedd26c7fe6acc9685444493a165a35ecc087b33c2db3627f3ea10b":
    raise ValueError(f"Изменилась контрольная сумма XFeat: {weight}")
PY
