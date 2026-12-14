export RERUN_ANALYTICS_ENABLED=false
source scripts/room/env.sh
export I=scripts/studio V=.lab/studio
export PYTHONPATH="$I:$PYTHONPATH"
mkdir -p "$V"
