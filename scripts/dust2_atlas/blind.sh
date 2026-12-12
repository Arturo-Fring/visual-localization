#!/usr/bin/env bash
# Доступные файлы карты в отдельном корне. Проверяем тот же поток решений.
set -eu
source scripts/dust2_atlas/env.sh
for site in "$@"; do
    d="$B/$site"
    sandbox=$(mktemp -d "$B/isolated.XXXXXX")
    mkdir "$sandbox/clean"
    ln -s "$PWD/$d/K.npy" "$sandbox/"
    ln -s "$PWD/$d/clean/"{sparse.npz,topology.json} "$sandbox/clean/"
    MOTION_ROOT=$sandbox "$G" "$T/places.py" rgb "$d"/queries/*.png > "$sandbox/replay.jsonl"
    "$C" - "$sandbox/replay.jsonl" "$d/clean/live.jsonl" <<'PY'
import json,sys
def read(path):
    with open(path) as f:return [{k:v for k,v in json.loads(s).items() if k!='ms'} for s in f]
a,b=map(read,sys.argv[1:])
assert a==b and a
print(len(a),'OK')
PY
done
