#!/bin/bash
#SBATCH --partition=short
#SBATCH --cpus-per-task=2
#SBATCH --mem=12G
#SBATCH --time=01:00:00
set -euo pipefail
p=/cs/labs/daphna/tomn/projects
study=$p/cifar100_probcover_all_20261202
export PYTHONPATH="$p/cifar100_herding_20261119/source:$p/vast_followup_20261024/runtime_deps:$p/vast_expanded_20261019/runtime_deps"
export PYTHONDONTWRITEBYTECODE=1 OPENBLAS_NUM_THREADS=2 OMP_NUM_THREADS=2 MKL_NUM_THREADS=2
export MPLCONFIGDIR="$study/matplotlib_cache"
exec "$p/daphna_lab/.venv-vast/bin/python" -u "$study/run.py" "${1:-$SLURM_ARRAY_TASK_ID}"
