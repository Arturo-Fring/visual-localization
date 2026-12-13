#!/usr/bin/env bash
# Экспорт установленной карты в локальный кэш исследования.
set -euo pipefail
cs="${CS2_GAME:-$HOME/.steam/steam/steamapps/common/Counter-Strike Global Offensive/game/csgo}"
vrf="${VRF:-$HOME/tools/source2viewer/Source2Viewer-CLI}"
out=.lab/transfer/office
mkdir -p "$out"
"$vrf" --version
sha256sum "$cs/maps/cs_office.vpk" "$vrf"
"$vrf" -i "$cs/maps/cs_office.vpk" -f maps/cs_office.vmap_c --gltf_export_format gltf --gltf_export_materials -o "$out/cs_office.gltf" -q
