#!/bin/bash
set -euo pipefail
p=/cs/labs/daphna/tomn/projects
work=$p/cifar100_uncertain_uncovered_20261203
src=$p/cifar100_herding_20261119/source
export PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=3 OPENBLAS_NUM_THREADS=3 MKL_NUM_THREADS=3
export PYTHONPATH="$work:$src:$p/vast_followup_20261024/runtime_deps:$p/vast_expanded_20261019/runtime_deps"
export MPLCONFIGDIR="$work/mpl_cache"
cd "$src"
if [[ $1 == nearest ]]; then
    shift
    exec "$p/daphna_lab/.venv-vast/bin/python" -u "$work/nearest.py" "$@"
fi
exec "$p/daphna_lab/.venv-vast/bin/python" -u "$work/run.py" --bootstrap "$@"
