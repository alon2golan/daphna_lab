#!/bin/bash
set -euo pipefail
p=/cs/labs/daphna/tomn/projects
base=$p/cifar100_covsplit_20261208
export TRANSFER_ROOT=$base/$1
shift
source_tree=$p/cifar100_herding_20261119/source
export PYTHONPATH="$base:$p/cifar100_uncertain_uncovered_20261203:$source_tree:$p/vast_followup_20261024/runtime_deps:$p/vast_expanded_20261019/runtime_deps"
export PYTHONDONTWRITEBYTECODE=1 OPENBLAS_NUM_THREADS=3 OMP_NUM_THREADS=3 MKL_NUM_THREADS=3 MPLCONFIGDIR="$TRANSFER_ROOT/mpl_cache"
cd "$source_tree"
exec "$p/daphna_lab/.venv-vast/bin/python" -u "$base/transfer_driver.py" "$@"
