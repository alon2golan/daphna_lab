#!/bin/bash
set -euo pipefail
p=/cs/labs/daphna/tomn/projects
work=$p/cifar100_released_weight_noise_draws_20261203
src=$p/cifar100_herding_20261119/source
export PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=3 OPENBLAS_NUM_THREADS=3 MKL_NUM_THREADS=3
export PYTHONPATH="$work:$p/cifar100_geometry_noise_moments_20261203:$p/cifar100_residual_support_20261203:$src:$p/vast_followup_20261024/runtime_deps:$p/vast_expanded_20261019/runtime_deps"
cd "$src"
exec "$p/daphna_lab/.venv-vast/bin/python" -u "$work/released_draws.py"
