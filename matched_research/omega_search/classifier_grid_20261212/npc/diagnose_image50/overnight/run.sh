#!/usr/bin/env bash
set -euo pipefail
p=/cs/labs/daphna/tomn/projects
work="$SLURM_SUBMIT_DIR"
orig="$p/cifar_matched_npc_20261127"
src="$orig/active_learning_with_label_noise-733651bb0943a96392895103eb2ffc4e99a7c7d1/deep-al"
export PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1
export OPENBLAS_NUM_THREADS=2 OMP_NUM_THREADS=2 MKL_NUM_THREADS=2
export PYTHONPATH="$work:$p/neighbour_10000_20261215:$orig/source:$src:$orig/runtime_deps:$p/vast_followup_20261024/runtime_deps:$p/vast_expanded_20261019/runtime_deps"
export MPLCONFIGDIR="$work/logs/mpl"
export TMPDIR="${SLURM_TMPDIR:-/tmp}"
cd "$work"
"$p/daphna_lab/.venv-vast/bin/python" -u replay.py "$SLURM_ARRAY_TASK_ID" "$@"
