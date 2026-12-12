#!/usr/bin/env bash
set -euo pipefail
p=/cs/labs/daphna/tomn/projects
d=$p/classifier_grid_20261212/tiny
s=$p/cifar100_herding_20261119/source
export PYTHONPATH="$p/cifar100_covsplit_20261208:$p/cifar100_uncertain_uncovered_20261203:$s:$p/vast_followup_20261024/runtime_deps:$p/vast_expanded_20261019/runtime_deps"
export PYTHONDONTWRITEBYTECODE=1 OPENBLAS_NUM_THREADS=$SLURM_CPUS_PER_TASK OMP_NUM_THREADS=$SLURM_CPUS_PER_TASK MKL_NUM_THREADS=$SLURM_CPUS_PER_TASK
export MPLCONFIGDIR="$d/mpl_cache" TMPDIR="$(mktemp -d /dev/shm/grid-tiny.XXXXXXXX)"
cd "$s"
exec "$p/daphna_lab/.venv-vast/bin/python" -u "$d/measure.py" "$@"
