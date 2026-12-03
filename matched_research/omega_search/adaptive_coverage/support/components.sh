#!/bin/bash
set -euo pipefail
p=/cs/labs/daphna/tomn/projects
w=$p/cifar100_residual_support_20261203
lib=$p/cifar100_support_pool_confirm_20261203
src=$p/cifar100_herding_20261119/source
export PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
export PYTHONPATH="$lib:$src:$p/vast_followup_20261024/runtime_deps:$p/vast_expanded_20261019/runtime_deps"
# Refresh the native export after the last saturation classifier writes its metrics.
bash "$p/cifar100_saturation_weights_20261203/job.sh" collect
cd "$src"
exec "$p/daphna_lab/.venv-vast/bin/python" "$w/components.py"
