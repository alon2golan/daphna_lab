#!/bin/bash
#SBATCH --partition=short
#SBATCH --cpus-per-task=2
#SBATCH --mem=18G
#SBATCH --time=01:30:00
set -euo pipefail
p=/cs/labs/daphna/tomn/projects
study=$p/cifar100_backup_consensus_20261202
export PYTHONPATH="$p/cifar100_broadcast_margin_20261129/sparse:$study:$p/cifar100_js_followup_20261120/source:$p/vast_followup_20261024/runtime_deps:$p/vast_expanded_20261019/runtime_deps"
export PYTHONDONTWRITEBYTECODE=1 OPENBLAS_NUM_THREADS=2 OMP_NUM_THREADS=2 MKL_NUM_THREADS=2
cd "$p/cifar100_js_followup_20261120/source"
exec "$p/daphna_lab/.venv-vast/bin/python" -u "$study/large_replication/large.py" "$SLURM_ARRAY_TASK_ID"
