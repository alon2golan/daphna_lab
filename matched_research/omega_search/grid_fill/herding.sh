#!/bin/bash
#SBATCH --partition=short
#SBATCH --gres=gg:g0:1,vmem:8g
#SBATCH --cpus-per-task=2
#SBATCH --mem=24G
#SBATCH --time=12:00:00
set -euo pipefail
p=/cs/labs/daphna/tomn/projects
work=$p/cifar100_grid_fill_20261201
src=$p/cifar100_herding_20261119/source
export PYTHONDONTWRITEBYTECODE=1 OPENBLAS_NUM_THREADS=2 OMP_NUM_THREADS=2 MKL_NUM_THREADS=2
export PYTHONPATH="$work:$src:$p/vast_followup_20261024/runtime_deps:$p/vast_expanded_20261019/runtime_deps"
export MPLCONFIGDIR="$work/matplotlib_cache"
cd "$src"
if [[ "${1:-}" == prepare ]]; then
    exec "$p/daphna_lab/.venv-vast/bin/python" -u "$work/herding.py"
fi
exec "$p/daphna_lab/.venv-vast/bin/python" -u "$work/herding.py" "$SLURM_ARRAY_TASK_ID"
