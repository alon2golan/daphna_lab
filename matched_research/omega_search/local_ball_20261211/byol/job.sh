#!/bin/bash
set -euo pipefail
p=/cs/labs/daphna/tomn/projects
w=$(cd "$(dirname "$0")" && pwd)
src=$p/cifar100_herding_20261119/source
export PYTHONDONTWRITEBYTECODE=1 OPENBLAS_NUM_THREADS=3 OMP_NUM_THREADS=3 MKL_NUM_THREADS=3 MPLCONFIGDIR="$w/mpl_cache"
export PYTHONPATH="$w/..:$p/cifar100_uncertain_uncovered_20261203:$src:$p/vast_followup_20261024/runtime_deps:$p/vast_expanded_20261019/runtime_deps"
cd "$src"
exec "$p/daphna_lab/.venv-vast/bin/python" -u "$w/run_study.py" "$@"
