#!/usr/bin/env bash
#SBATCH --partition=short
#SBATCH --gres=gpu:rtx2080:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=24G
#SBATCH --time=00:55:00
#SBATCH --job-name=npc-audit
set -euo pipefail

work=$1
shift
projects=/cs/labs/daphna/tomn/projects
official="$projects/cifar_matched_npc_20261127"
archive="$projects/cifar_npc_rank_confirm_20261128"
graph="$projects/cifar_npc_cap_exact_20261128/results/geometry.npz"
export PYTHONPATH="$work/source:$official/source:$official/runtime_deps:$projects/vast_followup_20261024/runtime_deps:$projects/vast_expanded_20261019/runtime_deps"
export PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2
export MPLCONFIGDIR="$work/matplotlib_cache"
mkdir -p "$MPLCONFIGDIR"
"$projects/daphna_lab/.venv-vast/bin/python" -u "$work/source/audit_fit.py" \
  "${SLURM_ARRAY_TASK_ID:-3}" "$official" "$archive" "$graph" "$work/results" "$@"
