#!/bin/bash
set -euo pipefail
cd "$SLURM_SUBMIT_DIR"
export OMP_NUM_THREADS=3 OPENBLAS_NUM_THREADS=3 MKL_NUM_THREADS=3 PYTHONDONTWRITEBYTECODE=1
banks=(byol simclr imagenet50)
ks=(13 0 1 2 3 5 7 10 20 30 50 100 200 500 1000)
id=$SLURM_ARRAY_TASK_ID
bank=${banks[id%3]}
ix=$((id/3))
py=/cs/labs/daphna/tomn/projects/daphna_lab/.venv-vast/bin/python
if [[ "$1" == sweep ]]; then exec "$py" -u engine.py "$bank" "${ks[ix]}"; fi
exec "$py" -u "$1.py" "$bank" "$ix"
