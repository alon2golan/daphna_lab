#!/bin/bash
#SBATCH --partition=short
#SBATCH --cpus-per-task=4
#SBATCH --mem=6G
#SBATCH --time=00:30:00
set -eu
base=/cs/labs/daphna/tomn/projects
export PYTHONPATH="$base/cifar100_js_followup_20261120/source:$base/vast_followup_20261024/runtime_deps:$base/vast_expanded_20261019/runtime_deps"
export OPENBLAS_NUM_THREADS=2 OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 PYTHONDONTWRITEBYTECODE=1
"$base/daphna_lab/.venv-vast/bin/python" -u evaluate.py "$SLURM_ARRAY_TASK_ID" "metrics_$SLURM_ARRAY_TASK_ID.csv"
