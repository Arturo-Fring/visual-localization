source scripts/dust2_topology/env.sh
export F=scripts/dust2_field W=.lab/dust2/field ML=.lab/envs/cpu-geometry/bin/python
export PYTHONPATH="$F:$PYTHONPATH"
export OMP_NUM_THREADS=2
