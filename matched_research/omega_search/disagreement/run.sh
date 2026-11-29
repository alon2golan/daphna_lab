#!/bin/bash
#SBATCH --partition=short
#SBATCH --gres=gg:g0:1,vmem:8g
#SBATCH --cpus-per-task=8
#SBATCH --mem=24G
#SBATCH --time=2-00:00:00
set -euo pipefail
proj=/cs/labs/daphna/tomn/projects
study=$proj/cifar100_broadcast_margin_20261129
export PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=8 OPENBLAS_NUM_THREADS=8 MKL_NUM_THREADS=8
export PYTHONPATH="$proj/cifar100_js_followup_20261120/source:$proj/vast_followup_20261024/runtime_deps:$proj/vast_expanded_20261019/runtime_deps"
export MPLCONFIGDIR="$study/mpl_$SLURM_ARRAY_TASK_ID"
cd "$proj/cifar100_js_followup_20261120/source"
"$proj/daphna_lab/.venv-vast/bin/python" -u "$study/run.py" "$SLURM_ARRAY_TASK_ID" --stop "${1:-2000}"
