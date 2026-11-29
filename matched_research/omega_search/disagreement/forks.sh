#!/bin/bash
#SBATCH --partition=short
#SBATCH --cpus-per-task=2
#SBATCH --mem=6G
#SBATCH --time=00:30:00
set -euo pipefail
proj=/cs/labs/daphna/tomn/projects
study=$proj/cifar100_broadcast_margin_20261129
export PYTHONPATH="$proj/cifar100_js_followup_20261120/source:$proj/vast_followup_20261024/runtime_deps:$proj/vast_expanded_20261019/runtime_deps"
export PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 MKL_NUM_THREADS=2
"$proj/daphna_lab/.venv-vast/bin/python" -u "$study/forks.py" "$SLURM_ARRAY_TASK_ID" \
    --ranking "$study/ranking_source.py" --directory "$study/one_batch"
