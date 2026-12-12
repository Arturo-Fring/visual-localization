#!/usr/bin/env bash
set -eu
source scripts/dust2_atlas/env.sh
for site in "$@"; do
    export MOTION_ROOT=$B/$site
    "$C" "$T/layers.py" refine_pix
    "$G" "$T/query.py" loops rootclean fused clean z_mapk z_pix z_da3 z_vggt z_refine_pix
    "$G" "$T/blend.py" clean clearnet dual
    "$G" "$T/joint.py"
    "$C" "$T/agree.py"
    "$C" "$T/score.py" map loops rootclean fused clean clearnet dual joint rescue agree sl4 chain_{mapk,pix,da3,vggt} bridge_{mapk,pix,da3,vggt} z_{mapk,pix,da3,vggt,refine_pix}
    "$C" "$T/score.py" local da3 vggt mapk pix
    "$C" "$T/rays.py" refine_pix refine_mapk refine_da3 refine_vggt
    "$C" "$T/measure.py" pix mapk da3 vggt refine_pix refine_mapk refine_da3 refine_vggt
done
