#!/bin/bash
#SBATCH --partition=short
#SBATCH --mem=18G
#SBATCH --cpus-per-task=2
#SBATCH --time=03:00:00
set -euo pipefail
p=/cs/labs/daphna/tomn/projects
root=${NATIVE_POOL_ROOT:-$p/cifar100_native_40k_support_20261203}
src=$p/cifar100_herding_20261119/source
export PYTHONPATH="$p/cifar100_probcover_heads_20261202:$src:$p/vast_followup_20261024/runtime_deps:$p/vast_expanded_20261019/runtime_deps"
export PYTHONDONTWRITEBYTECODE=1 OPENBLAS_NUM_THREADS=2 MKL_NUM_THREADS=2 OMP_NUM_THREADS=2
cd "$src"
exec "$p/daphna_lab/.venv-vast/bin/python" -u "$root/${NATIVE_POOL_ENTRY:-native_pool.py}" "$@" ${SLURM_ARRAY_TASK_ID:+"$SLURM_ARRAY_TASK_ID"}
