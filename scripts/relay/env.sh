source scripts/studio/env.sh
export X=scripts/relay Y=.lab/relay
export PYTHONPATH="$X:$PYTHONPATH"
mkdir -p "$Y"
