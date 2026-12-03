#!/bin/bash
#SBATCH --partition=short
#SBATCH --mem=20G
#SBATCH --cpus-per-task=2
#SBATCH --time=03:30:00
set -euo pipefail
p=/cs/labs/daphna/tomn/projects
study=$p/cifar100_partition_weights_20261203
src=$p/cifar100_herding_20261119/source
export PYTHONPATH="$study:$p/cifar100_probcover_heads_20261202:$p/cifar100_broadcast_margin_20261129/sparse:$src:$p/vast_followup_20261024/runtime_deps:$p/vast_expanded_20261019/runtime_deps"
export PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2
cd "$src"
if [[ "${1:-}" == early ]]; then
  exec "$p/daphna_lab/.venv-vast/bin/python" -u "$study/confirmation/run_confirm.py" "$SLURM_ARRAY_TASK_ID" --one-nn
fi
exec "$p/daphna_lab/.venv-vast/bin/python" -u "$study/confirmation/run_confirm.py" "${1:-$SLURM_ARRAY_TASK_ID}"
