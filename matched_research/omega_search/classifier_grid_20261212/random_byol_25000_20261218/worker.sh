#!/bin/bash
set -euo pipefail
p=/cs/labs/daphna/tomn/projects
work="$SLURM_SUBMIT_DIR"
src="$p/cifar100_herding_20261119/source"
export PYTHONPATH="$work:$p/itai_classifier_20261215:$p/neighbour_10000_20261215:$p/prototype_transfer_20261211:$src:$p/vast_followup_20261024/runtime_deps:$p/vast_expanded_20261019/runtime_deps"
export PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1
export MPLCONFIGDIR="$work/logs/mpl" OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
export TMPDIR="$(mktemp -d /dev/shm/random25.XXXXXXXX)"
trap 'rmdir "$TMPDIR" 2>/dev/null || true' EXIT
cd "$src"
"$p/daphna_lab/.venv-vast/bin/python" -u "$work/grid25.py" "$1" "$SLURM_ARRAY_TASK_ID"
