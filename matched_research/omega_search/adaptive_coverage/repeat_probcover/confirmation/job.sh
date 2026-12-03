#!/bin/bash
#SBATCH --partition=short
#SBATCH --cpus-per-task=2
#SBATCH --mem=16G
#SBATCH --time=01:30:00
set -euo pipefail
p=/cs/labs/daphna/tomn/projects
root=$p/cifar100_corrected_pc_confirmation_20261203
src=$p/cifar100_herding_20261119/source
export PYTHONDONTWRITEBYTECODE=1 OPENBLAS_NUM_THREADS=2 OMP_NUM_THREADS=2 MKL_NUM_THREADS=2
export PYTHONPATH="$root:$p/cifar100_partition_weights_20261203:$p/cifar100_probcover_heads_20261202:$p/cifar100_broadcast_margin_20261129/sparse:$src:$p/vast_followup_20261024/runtime_deps:$p/vast_expanded_20261019/runtime_deps"
cd "$src"
exec "$p/daphna_lab/.venv-vast/bin/python" -u "$root/study.py" "$@" ${SLURM_ARRAY_TASK_ID:+"$SLURM_ARRAY_TASK_ID"}
