#!/bin/bash
set -euo pipefail
p=/cs/labs/daphna/tomn/projects
w=$p/cifar100_geometry_noise_moments_20261203
lib=$p/cifar100_support_pool_confirm_20261203
src=$p/cifar100_herding_20261119/source
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1
export PYTHONPATH="$lib:$src:$p/vast_followup_20261024/runtime_deps:$p/vast_expanded_20261019/runtime_deps"
cd "$src"
exec "$p/daphna_lab/.venv-vast/bin/python" "$w/native_interaction.py"
