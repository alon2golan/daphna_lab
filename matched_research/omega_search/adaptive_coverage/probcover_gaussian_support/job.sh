#!/bin/bash
#SBATCH --partition=short
#SBATCH --cpus-per-task=3
#SBATCH --mem=24G
#SBATCH --time=02:30:00
set -euo pipefail
p=/cs/labs/daphna/tomn/projects
r=$p/cifar100_pc_gaussian_support_20261203
src=$p/cifar100_herding_20261119/source
export PYTHONPATH="$r:$p/cifar100_per_pick_support_20261203:$p/cifar100_shared_support_20261203:$p/cifar100_agreement_slope_20261203:$p/cifar100_broadcast_margin_20261129/sparse:$src:$p/vast_followup_20261024/runtime_deps:$p/vast_expanded_20261019/runtime_deps"
export PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2
cd "$src"
exec "$p/daphna_lab/.venv-vast/bin/python" -u "$r/study.py" "$@" ${SLURM_ARRAY_TASK_ID:+"$SLURM_ARRAY_TASK_ID"}
