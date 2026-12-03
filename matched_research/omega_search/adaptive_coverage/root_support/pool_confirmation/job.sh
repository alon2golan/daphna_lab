#!/bin/bash
set -euo pipefail
p=/cs/labs/daphna/tomn/projects
w=$p/cifar100_sqrt_vote_40k_20261203
src=$p/cifar100_herding_20261119/source
export PYTHONPATH="$p/cifar100_native_40k_support_20261203:$p/cifar100_probcover_heads_20261202:$src:$p/vast_followup_20261024/runtime_deps:$p/vast_expanded_20261019/runtime_deps"
export PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=3 OPENBLAS_NUM_THREADS=3 MKL_NUM_THREADS=3
cd "$src"
exec "$p/daphna_lab/.venv-vast/bin/python" -u "$w/transfer.py" "$@"
