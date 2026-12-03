#!/bin/bash
set -euo pipefail
p=/cs/labs/daphna/tomn/projects
w=$p/cifar100_released_weight_asym_rates_20261203
src=$p/cifar100_herding_20261119/source
export PYTHONDONTWRITEBYTECODE=1 OPENBLAS_NUM_THREADS=3 OMP_NUM_THREADS=3 MKL_NUM_THREADS=3
export MPLCONFIGDIR="$w/mpl_cache"
base="$src:$p/vast_followup_20261024/runtime_deps:$p/vast_expanded_20261019/runtime_deps"
cd "$src"
if [[ $1 == acquire ]]; then
    shift
    export PYTHONPATH="$w/pinned_same_device:$p/cifar100_published_uherding_byol_20261203:$p/cifar100_residual_support_20261203:$base"
    exec "$p/daphna_lab/.venv-vast/bin/python" -u "$w/acquire.py" "$@"
fi
export PYTHONPATH="$p/cifar100_released_u_fresh_20261203:$p/cifar100_fresh_plain_pc_20261203:$p/cifar100_partition_weights_20261203:$p/cifar100_probcover_heads_20261202:$p/cifar100_broadcast_margin_20261129/sparse:$base"
exec "$p/daphna_lab/.venv-vast/bin/python" -u "$w/folds.py" "$@"
