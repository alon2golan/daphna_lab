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
elif [[ "$1" == verify-takeover ]]; then
  "$proj/daphna_lab/.venv-vast/bin/python" -u "$study/scores/takeover/verify_full.py"
elif [[ "$1" == replicate ]]; then
  "$proj/daphna_lab/.venv-vast/bin/python" -u "$study/replicate.py" "$((20261207+SLURM_ARRAY_TASK_ID))"
elif [[ "$1" == split-replicate ]]; then
  "$proj/daphna_lab/.venv-vast/bin/python" -u "$study/split_replication.py" "$SLURM_ARRAY_TASK_ID"
else
  "$proj/daphna_lab/.venv-vast/bin/python" -u "$study/run.py" "$SLURM_ARRAY_TASK_ID"
fi
