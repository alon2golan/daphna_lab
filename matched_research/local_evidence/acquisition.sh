#!/usr/bin/env bash
#SBATCH --partition=short
#SBATCH --gres=gpu:rtx2080:1
#SBATCH --cpus-per-task=6
#SBATCH --mem=24G
#SBATCH --time=01:00:00
#SBATCH --job-name=npc-target-credit
set -euo pipefail
work=$1
projects=/cs/labs/daphna/tomn/projects
official=$projects/cifar_matched_npc_20261127
export PYTHONPATH="$official/source:$official/runtime_deps:$projects/vast_followup_20261024/runtime_deps:$projects/vast_expanded_20261019/runtime_deps"
export PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2
export MPLCONFIGDIR="$work/matplotlib_cache"
"$projects/daphna_lab/.venv-vast/bin/python" -u "$work/acquisition.py" "$SLURM_ARRAY_TASK_ID" "$work" "$official" "$2" --first-seed "${3:-77}"
