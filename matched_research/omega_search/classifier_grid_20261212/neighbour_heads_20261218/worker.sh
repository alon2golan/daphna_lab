#!/bin/bash
set -euo pipefail
cd "$SLURM_SUBMIT_DIR"
p=/cs/labs/daphna/tomn/projects
export PYTHONPATH="$p/neighbour_interpolation_20261218:$p/neighbour_10000_20261215"
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1
export CUDA_VISIBLE_DEVICES=""
"$p/daphna_lab/.venv-vast/bin/python" -u "$1.py" "$SLURM_ARRAY_TASK_ID"
