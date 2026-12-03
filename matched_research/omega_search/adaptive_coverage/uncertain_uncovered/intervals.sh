#!/bin/bash
set -euo pipefail
p=/cs/labs/daphna/tomn/projects
lib=$p/cifar100_support_pool_confirm_20261203
w=$p/cifar100_uncertain_uncovered_20261203
src=$p/cifar100_herding_20261119/source
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1
export PYTHONPATH="$lib:$src:$p/vast_followup_20261024/runtime_deps:$p/vast_expanded_20261019/runtime_deps"
cd "$src"
exec "$p/daphna_lab/.venv-vast/bin/python" "$lib/paired_intervals.py" "$w" "$lib/accuracy.csv" \
    --extra "$p/cifar100_residual_support_20261203" uncovered_support \
    --extra "$w" inner_bootstrap_support \
    --extra "$p/cifar100_probcover_heads_20261202/probcover_native.csv" probcover \
    --extra "$p/cifar100_npc_acquisition_heads_20261203" npc \
    --extra "$p/cifar100_npc_acquisition_heads_20261203" weighted_npc
