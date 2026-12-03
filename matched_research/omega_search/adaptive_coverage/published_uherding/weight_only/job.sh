#!/bin/bash
set -euo pipefail
p=/cs/labs/daphna/tomn/projects
work=$p/cifar100_released_weight_only_20261203
release=$p/cifar100_published_uherding_byol_20261203
src=$p/cifar100_herding_20261119/source
export PYTHONDONTWRITEBYTECODE=1 OPENBLAS_NUM_THREADS=3 OMP_NUM_THREADS=3 MKL_NUM_THREADS=3
export PYTHONPATH="$release:$p/cifar100_residual_support_20261203:$src:$p/vast_followup_20261024/runtime_deps:$p/vast_expanded_20261019/runtime_deps"
export MPLCONFIGDIR="$work/mpl_cache"
runner=${UH_WEIGHT_RUNNER:-$work}
cd "$src"
exec "$p/daphna_lab/.venv-vast/bin/python" -u "$runner/study.py" "$@"
