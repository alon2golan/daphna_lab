#!/bin/bash
#SBATCH --partition=short
#SBATCH --gres=gpu:rtx2080:1
#SBATCH --cpus-per-task=2
#SBATCH --mem=20G
#SBATCH --time=02:00:00
set -euo pipefail
root=/cs/labs/daphna/tomn/projects
work=$root/cifar100_npc_bootstrap_weight_45k_20261129
official=$root/cifar_matched_npc_20261127
export PYTHONPATH="$official/source:$official/runtime_deps:$root/vast_followup_20261024/runtime_deps:$root/vast_expanded_20261019/runtime_deps"
export PYTHONDONTWRITEBYTECODE=1 OPENBLAS_NUM_THREADS=2 OMP_NUM_THREADS=2 MKL_NUM_THREADS=2
export MPLCONFIGDIR="$work/matplotlib_cache"
exec "$root/daphna_lab/.venv-vast/bin/python" -u "$work/code/complete_grid.py" "$SLURM_ARRAY_TASK_ID"
