#!/bin/bash
set -euo pipefail
p=/cs/labs/daphna/tomn/projects
work=$p/cifar100_${TRANSFER_SELECTOR:-local_ball}_20261211
src=$p/cifar100_herding_20261119/source
export PYTHONPATH="$work:$p/cifar100_covsplit_20261208:$p/cifar100_uncertain_uncovered_20261203:$src:$p/vast_followup_20261024/runtime_deps:$p/vast_expanded_20261019/runtime_deps"
export PYTHONDONTWRITEBYTECODE=1 OPENBLAS_NUM_THREADS=3 OMP_NUM_THREADS=3 MKL_NUM_THREADS=3 MPLCONFIGDIR="$work/transfer/$1/mpl_cache"
cd "$src"
exec "$p/daphna_lab/.venv-vast/bin/python" -u "$work/transfer/run.py" "$@"
