# Запуск из корня research-lab. Существующие окружения не изменяются.
export C=.lab/envs/da3-small-cpu/bin/python S=scripts/dust2_motion A=.lab/dust2/anchor
export P=.lab/envs/local-matching/bin/python G=.lab/envs/pi3-cuda/bin/python R=.lab/envs/rerun/bin
export T=scripts/dust2_atlas B=.lab/dust2/atlas U="$HOME/workbench/model-lab" V=.lab/envs/vggt-cuda/bin/python
export PYTHONPATH="$T:$A/deps:.:scripts:$S:scripts/dust2_anchor" OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=4
export PYTORCH_ALLOC_CONF=expandable_segments:True
