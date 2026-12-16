source scripts/relay/env.sh
export Z=scripts/survey_lab E=.lab/survey_lab
export PYTHONPATH="$Z:.lab/sources/XFeat:$PYTHONPATH"
export OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=1
