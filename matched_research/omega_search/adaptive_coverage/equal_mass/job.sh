#!/bin/bash
set -euo pipefail
p=/cs/labs/daphna/tomn/projects
w=$p/cifar100_equal_mass_20261203
src=$p/cifar100_herding_20261119/source
export PYTHONDONTWRITEBYTECODE=1 OPENBLAS_NUM_THREADS=3 OMP_NUM_THREADS=3 MKL_NUM_THREADS=3
export PYTHONPATH="$w:$p/cifar100_budget_radius_20261203:$p/cifar100_metric_neighbors_20261203:$p/cifar100_shared_support_20261203:$p/cifar100_agreement_slope_20261203:$p/cifar100_broadcast_margin_20261129/sparse:$src:$p/vast_followup_20261024/runtime_deps:$p/vast_expanded_20261019/runtime_deps"
export MPLCONFIGDIR="$w/mpl_cache"
cd "$src"
exec "$p/daphna_lab/.venv-vast/bin/python" -u "$w/study.py" "$@"
