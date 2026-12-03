#!/bin/bash
set -euo pipefail
p=/cs/labs/daphna/tomn/projects
w=$p/cifar100_agreement_slope_20261203
src=$p/cifar100_herding_20261119/source
export PYTHONPATH="$w:$src:$p/vast_followup_20261024/runtime_deps:$p/vast_expanded_20261019/runtime_deps"
export PYTHONDONTWRITEBYTECODE=1 OPENBLAS_NUM_THREADS=3 MKL_NUM_THREADS=3 OMP_NUM_THREADS=3
export MPLCONFIGDIR="$w/mpl_cache"
cd "$src"
if [[ $1 == nearest ]]; then
    shift
    exec "$p/daphna_lab/.venv-vast/bin/python" -u "$w/nearest.py" "$@"
fi
exec "$p/daphna_lab/.venv-vast/bin/python" -u "$w/calibrate.py" "$@"
