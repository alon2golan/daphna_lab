#!/usr/bin/env bash
#SBATCH --partition=short
#SBATCH --gres=gpu:rtx2080:1
#SBATCH --cpus-per-task=6
#SBATCH --mem=24G
#SBATCH --time=01:00:00
set -euo pipefail
root=/cs/labs/daphna/tomn/projects
work=$root/cifar100n_expansion_20261129/npc
official=$root/cifar_matched_npc_20261127
export PYTHONPATH="$work/code:$official/source:$official/runtime_deps:$root/vast_followup_20261024/runtime_deps:$root/vast_expanded_20261019/runtime_deps"
export PYTHONDONTWRITEBYTECODE=1 OPENBLAS_NUM_THREADS=4 OMP_NUM_THREADS=4 MKL_NUM_THREADS=4
export MPLCONFIGDIR="$work/matplotlib_cache"
"$root/daphna_lab/.venv-vast/bin/python" -u "$work/code/run.py" "$1" "$SLURM_ARRAY_TASK_ID" "$work"
