#!/bin/bash
#SBATCH --partition=short
#SBATCH --gres=gg:g0:1,vmem:8g
#SBATCH --cpus-per-task=8
#SBATCH --mem=24G
#SBATCH --time=2-00:00:00
#SBATCH --job-name=omega-bootstrap
set -euo pipefail
projects=/cs/labs/daphna/tomn/projects
work=$projects/cifar100_omega_bootstrap_20261129
source_dir=$projects/cifar100_herding_20261119/source
export PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=8 OPENBLAS_NUM_THREADS=8 MKL_NUM_THREADS=8
export PYTHONPATH="$source_dir:$projects/vast_followup_20261024/runtime_deps:$projects/vast_expanded_20261019/runtime_deps"
export MPLCONFIGDIR="$work/matplotlib_cache"
cd "$source_dir"
if [[ ${1:-} == prepare ]]; then
  exec "$projects/daphna_lab/.venv-vast/bin/python" "$work/run.py"
fi
exec "$projects/daphna_lab/.venv-vast/bin/python" -u "$work/run.py" "$SLURM_ARRAY_TASK_ID"
