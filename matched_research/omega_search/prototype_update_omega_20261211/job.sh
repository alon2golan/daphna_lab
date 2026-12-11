#!/bin/bash
set -euo pipefail
p=/cs/labs/daphna/tomn/projects
w=$p/prototype_update_omega_20261211
src=$p/cifar100_herding_20261119/source
export PYTHONPATH="$p/imagenet50_covsplit_20261208:$p/cifar100_covsplit_20261208:$p/cifar100_uncertain_uncovered_20261203:$src:$p/vast_followup_20261024/runtime_deps:$p/vast_expanded_20261019/runtime_deps"
export PYTHONDONTWRITEBYTECODE=1 OPENBLAS_NUM_THREADS=3 MKL_NUM_THREADS=3 OMP_NUM_THREADS=3 MPLCONFIGDIR="$w/mpl_cache"
export TMPDIR="$(mktemp -d /dev/shm/mu.XXXXXXXX)"
cd "$src"
exec "$p/daphna_lab/.venv-vast/bin/python" -u "$w/run.py" "$@"
