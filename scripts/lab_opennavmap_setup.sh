#!/usr/bin/env bash
# Добавить зависимости слияния к существующему CPU-профилю LiteVLoc.
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/.."
root="$PWD"
base="$root/.lab/envs/litevloc"
profile="$root/.lab/envs/opennavmap"
estimator="$root/.lab/upstream/pose_estimation_models"
revision=a78dfddc7508434c4b4160c18c7e4ca9ba5ca461

if [[ ! -x "$base/bin/python" ]]; then
  bash scripts/lab_litevloc_setup.sh
fi
if [[ ! -e "$estimator/.git" ]]; then
  git init -q "$estimator"
  git -C "$estimator" fetch --depth 1 https://github.com/gogojjh/pose_estimation_models.git "$revision"
  git -C "$estimator" checkout --detach FETCH_HEAD
fi
[[ "$(git -C "$estimator" rev-parse HEAD)" == "$revision" ]]
git -C "$estimator" submodule update --init --recursive estimator/third_party/mast3r

if [[ ! -x "$profile/bin/python" ]]; then
  uv venv --python "$base/bin/python" "$profile"
fi
"$profile/bin/python" - "$base" <<'PY'
from pathlib import Path
import sys
import sysconfig

base = Path(sys.argv[1]) / "lib/python3.12/site-packages"
pth = Path(sysconfig.get_path("purelib")) / "litevloc.pth"
pth.write_text(f"import site; site.addsitedir({str(base)!r})\n")
PY
# PyTorch CPU и NumPy уже доступны из LiteVLoc. Не загружать PyTorch по зависимостям.
uv pip install --no-deps --python "$profile/bin/python" \
  gtsam==4.2.2 codetiming==1.4.0 colorama==0.4.6 py3-wget==1.0.13 roma==1.8.0
"$profile/bin/python" -c 'import gtsam, numpy, torch, rerun; assert numpy.__version__ == "1.26.4"; print(torch.__version__)'
