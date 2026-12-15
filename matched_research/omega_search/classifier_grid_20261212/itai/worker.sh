#!/bin/bash
set -euo pipefail
p=/cs/labs/daphna/tomn/projects
work="$SLURM_SUBMIT_DIR"
src="$p/cifar100_herding_20261119/source"
export PYTHONPATH="$work:$p/neighbour_10000_20261215:$src:$p/vast_followup_20261024/runtime_deps:$p/vast_expanded_20261019/runtime_deps"
export PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1
export MPLCONFIGDIR="$work/logs/mpl"
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS="${SLURM_CPUS_PER_TASK:-1}" MKL_NUM_THREADS="${SLURM_CPUS_PER_TASK:-1}"
export TMPDIR="$(mktemp -d /dev/shm/itai.XXXXXXXX)"
trap 'rmdir "$TMPDIR" 2>/dev/null || true' EXIT
cd "$src"
"$p/daphna_lab/.venv-vast/bin/python" -u "$work/$1.py" "$SLURM_ARRAY_TASK_ID" "${@:2}"
