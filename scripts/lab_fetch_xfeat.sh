#!/usr/bin/env bash
# Official pinned source; weights are shipped by upstream in the same tree.
set -euo pipefail
cd "$(dirname "$0")/.."
python3 - <<'PY'
from pathlib import Path
from uirs.research.lab import disk_preflight,storage_roots
print(disk_preflight(Path('.lab'),500_000_000,storage_roots()))
PY
if [[ ! -d .lab/sources/XFeat ]]; then
  timeout 180 git clone --no-checkout https://github.com/verlab/accelerated_features.git .lab/sources/XFeat
  git -C .lab/sources/XFeat checkout e92685f57f8318b18725c5c8c0bd28c7fe188d9a
fi
[[ "$(git -C .lab/sources/XFeat rev-parse HEAD)" == e92685f57f8318b18725c5c8c0bd28c7fe188d9a ]]
python3 - <<'PY'
from pathlib import Path
from uirs.research.lab import hash_file,write_json
source=Path('.lab/sources/XFeat').resolve()
weight=source/'weights/xfeat.pt'
checksum=hash_file(weight)
central=Path('.lab/weights').resolve()/(checksum+'.pt')
# Keep upstream checkout unchanged. Hardlink shares payload blocks on this filesystem.
if not central.exists(): central.hardlink_to(weight)
assert hash_file(central)==checksum
write_json(Path('.lab/xfeat-assets.json'),{'source':'https://github.com/verlab/accelerated_features','commit':'e92685f57f8318b18725c5c8c0bd28c7fe188d9a','license':'Apache-2.0','license_sha256':hash_file(source/'LICENSE'),'weight':str(central),'sha256':checksum,'bytes':central.stat().st_size,'status':'downloaded','environment':'.lab/envs/local-matching'})
PY
