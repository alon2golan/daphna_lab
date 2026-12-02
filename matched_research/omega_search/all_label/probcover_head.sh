#!/bin/bash
#SBATCH --partition=short
#SBATCH --gres=gg:g0:1,vmem:8g
#SBATCH --cpus-per-task=2
#SBATCH --mem=24G
#SBATCH --time=03:00:00
set -euo pipefail
proj=/cs/labs/daphna/tomn/projects
work=$proj/cifar100_probcover_heads_20261202
src=$proj/cifar100_herding_20261119/source
export PYTHONDONTWRITEBYTECODE=1 OPENBLAS_NUM_THREADS=2 OMP_NUM_THREADS=2 MKL_NUM_THREADS=2
export PYTHONPATH="$work:$src:$proj/vast_followup_20261024/runtime_deps:$proj/vast_expanded_20261019/runtime_deps"
export MPLCONFIGDIR="$work/matplotlib_cache"
cd "$src"
if [[ "${1:-}" == prepare ]]; then
    exec "$proj/daphna_lab/.venv-vast/bin/python" -u "$work/probcover_head.py" prepare
fi
read -r condition method < <(sed -n "$((SLURM_ARRAY_TASK_ID+1))p" "$work/tasks.txt")
exec "$proj/daphna_lab/.venv-vast/bin/python" -u "$work/probcover_head.py" "$condition" "$method"
