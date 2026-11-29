#!/bin/bash
#SBATCH --partition=short
#SBATCH --cpus-per-task=2
#SBATCH --mem=16G
#SBATCH --time=06:00:00
#SBATCH --job-name=omega-weight-fork
set -euo pipefail
projects=/cs/labs/daphna/tomn/projects
source_dir=$projects/cifar100_herding_20261119/source
export PYTHONPATH="$source_dir:$projects/vast_followup_20261024/runtime_deps:$projects/vast_expanded_20261019/runtime_deps"
export PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 MKL_NUM_THREADS=2
cd "$source_dir"
exec "$projects/daphna_lab/.venv-vast/bin/python" -u "$projects/cifar100_omega_bootstrap_20261129/forks.py" "$SLURM_ARRAY_TASK_ID"
