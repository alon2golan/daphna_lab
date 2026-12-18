#!/bin/bash
set -euo pipefail
p=/cs/labs/daphna/tomn/projects
cd "$SLURM_SUBMIT_DIR"
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 PYTHONDONTWRITEBYTECODE=1
export PYTHONPATH="$PWD:$p/neighbour_10000_20261215"
py="$p/daphna_lab/.venv-vast/bin/python"
case "$1" in
    lock) "$py" -u lock.py ;;
    check) "$py" -u check.py ;;
    test|validation) "$py" -u study.py "$SLURM_ARRAY_TASK_ID" "$1" ;;
    *) exit 1 ;;
esac
