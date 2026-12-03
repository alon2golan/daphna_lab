#!/bin/bash
set -euo pipefail
p=/cs/labs/daphna/tomn/projects
w=$p/cifar100_barlow_support_20261203
src=$p/cifar100_herding_20261119/source
export PYTHONPATH="$w:$p/cifar100_uncertain_uncovered_20261203:$src:$p/vast_followup_20261024/runtime_deps:$p/vast_expanded_20261019/runtime_deps"
export PYTHONDONTWRITEBYTECODE=1
export OMP_NUM_THREADS=${SLURM_CPUS_PER_TASK:-3} OPENBLAS_NUM_THREADS=${SLURM_CPUS_PER_TASK:-3} MKL_NUM_THREADS=${SLURM_CPUS_PER_TASK:-3}
export MPLCONFIGDIR="$w/mpl_cache"
cd "$src"
exec "$p/daphna_lab/.venv-vast/bin/python" -u "$w/study_transfer.py" "$@"
