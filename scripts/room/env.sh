source scripts/transfer/env.sh
export H=scripts/room U=.lab/room
export PYTHONPATH="$H:$PYTHONPATH"
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
