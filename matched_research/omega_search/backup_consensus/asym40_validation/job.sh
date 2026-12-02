#!/bin/bash
#SBATCH --partition=short
#SBATCH --gres=gg:g0:1,vmem:8g
#SBATCH --cpus-per-task=2
#SBATCH --mem=24G
#SBATCH --time=08:00:00
set -euo pipefail
p=/cs/labs/daphna/tomn/projects
work=$p/cifar100_asym40_confirmation_20261202
src=$p/cifar100_herding_20261119/source
export PYTHONDONTWRITEBYTECODE=1 OPENBLAS_NUM_THREADS=2 OMP_NUM_THREADS=2 MKL_NUM_THREADS=2
export PYTHONPATH="$work:$p/cifar100_margin_backup_20261202:$src:$p/vast_followup_20261024/runtime_deps:$p/vast_expanded_20261019/runtime_deps"
export MPLCONFIGDIR="$work/matplotlib_cache"
cd "$src"
exec "$p/daphna_lab/.venv-vast/bin/python" -u "$work/validate.py" "${1:-$SLURM_ARRAY_TASK_ID}"
