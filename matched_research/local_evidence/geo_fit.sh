#!/usr/bin/env bash
#SBATCH --partition=short
#SBATCH --gres=gpu:rtx2080:1
#SBATCH --cpus-per-task=6
#SBATCH --mem=12G
#SBATCH --time=01:00:00
#SBATCH --job-name=npc-geo-fit
set -euo pipefail
work=$1
projects=/cs/labs/daphna/tomn/projects
official=$projects/cifar_matched_npc_20261127
export PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2
export PYTHONPATH="$official/source:$official/runtime_deps:$projects/vast_followup_20261024/runtime_deps:$projects/vast_expanded_20261019/runtime_deps"
export MPLCONFIGDIR="$work/matplotlib_cache"
"$projects/daphna_lab/.venv-vast/bin/python" -u "$work/geo_fit.py" "$work" "$official" "$2/runs" \
    "$projects/cifar_npc_cap_exact_20261128/results/geometry.npz" "$3" "$SLURM_ARRAY_TASK_ID"
