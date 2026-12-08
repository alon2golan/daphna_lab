#!/bin/bash
set -euo pipefail
root=/cs/labs/daphna/tomn/projects/imagenet50_covsplit_20261208
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=4 MKL_NUM_THREADS=1
export PYTHONPATH=/cs/labs/daphna/itai.david/py_repos
p=/cs/labs/daphna/tomn/projects
split=train
if [[ ${SLURM_ARRAY_TASK_ID:-0} == 1 ]]; then split=test; fi
exec "$p/daphna_lab/.venv-vast/bin/python" -u "$root/extract.py" "$split" "$@"
