#!/usr/bin/env bash
# Получить и зафиксировать проверенные ревизии авторских исходников.
set -euo pipefail
cd "$(dirname "$0")/.."

fetch_source() {
  local name="$1" url="$2" revision="$3" destination=".lab/sources/$1"
  if [[ -d "$destination/.git" ]]; then
    local current
    current="$(git -C "$destination" rev-parse HEAD)"
    if [[ "$current" != "$revision" ]]; then
      echo "Ревизия $name отличается: $current, ожидалась $revision" >&2
      return 1
    fi
    echo "$name: $current"
    return
  fi
  mkdir -p "$destination"
  git -C "$destination" init -q
  git -C "$destination" remote add origin "$url"
  git -C "$destination" fetch --depth 1 origin "$revision"
  git -C "$destination" checkout --detach -q FETCH_HEAD
  echo "$name: $(git -C "$destination" rev-parse HEAD)"
}

fetch_source Pi3 https://github.com/yyfz/Pi3.git a65e87ee9fb84ee4fd7a15ff8d8a26d16119da99
fetch_source VGGT https://github.com/facebookresearch/vggt.git a288dd0f14786c93483e45524328726ab7b1b4ce
fetch_source SelaVPR https://github.com/Lu-Feng/SelaVPR.git 1790145001a46ca288a73aadec394907f83ef5be
