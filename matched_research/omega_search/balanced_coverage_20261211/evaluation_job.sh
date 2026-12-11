#!/bin/bash
set -euo pipefail
p=/cs/labs/daphna/tomn/projects
root=$p/covherding_balanced_coverage_20261211
src=$p/cifar100_herding_20261119/source
export PYTHONPATH="$p/imagenet50_covsplit_20261208:$p/cifar100_covsplit_20261208:$p/cifar100_uncertain_uncovered_20261203:$src:$p/vast_followup_20261024/runtime_deps:$p/vast_expanded_20261019/runtime_deps"
export PYTHONDONTWRITEBYTECODE=1 OPENBLAS_NUM_THREADS=3 MKL_NUM_THREADS=3 OMP_NUM_THREADS=3 MPLCONFIGDIR="$root/$1/mpl_cache"
cd "$src"
exec "$p/daphna_lab/.venv-vast/bin/python" -u "$root/${EVALUATION_DRIVER:-evaluation.py}" "$@"
