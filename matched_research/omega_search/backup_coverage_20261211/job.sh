#!/bin/bash
set -euo pipefail
p=/cs/labs/daphna/tomn/projects
w=$p/covherding_two_representative_20261211
src=$p/cifar100_herding_20261119/source
export PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 MKL_NUM_THREADS=2 MPLCONFIGDIR="$w/$1/mpl_cache"
export PYTHONPATH="$w/pinned:$p/imagenet50_covsplit_20261208:$p/cifar100_covsplit_20261208:$p/cifar100_uncertain_uncovered_20261203:$src:$p/vast_followup_20261024/runtime_deps:$p/vast_expanded_20261019/runtime_deps"
cd "$src"
exec "$p/daphna_lab/.venv-vast/bin/python" -u "$w/study.py" "$@"
