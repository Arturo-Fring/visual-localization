source scripts/dust2_atlas/env.sh
export L=scripts/dust2_topology H=.lab/dust2/topology
export PYTHONPATH="$L:$H/lib:$PYTHONPATH"
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=3
