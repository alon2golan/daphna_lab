#!/bin/bash
#SBATCH --partition=short
#SBATCH --cpus-per-task=2
#SBATCH --mem=10G
#SBATCH --time=06:00:00
set -euo pipefail
proj=/cs/labs/daphna/tomn/projects
study=$proj/cifar100_broadcast_margin_20261129/sparse
export PYTHONPATH="$proj/cifar100_js_followup_20261120/source:$proj/vast_followup_20261024/runtime_deps:$proj/vast_expanded_20261019/runtime_deps"
export PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2
cd "$proj/cifar100_js_followup_20261120/source"
if [[ "$1" == prepare ]]; then
  "$proj/daphna_lab/.venv-vast/bin/python" -u "$study/prepare.py"
else
  "$proj/daphna_lab/.venv-vast/bin/python" -u "$study/run.py" "$SLURM_ARRAY_TASK_ID"
fi
