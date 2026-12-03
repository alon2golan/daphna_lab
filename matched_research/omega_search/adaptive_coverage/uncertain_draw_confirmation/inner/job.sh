#!/bin/bash
set -euo pipefail
p=/cs/labs/daphna/tomn/projects
w=$p/cifar100_inner_support_draws_20261203
outer=$p/cifar100_uncertain_support_draws_20261203
src=$p/cifar100_herding_20261119/source
cd "$outer"
sha256sum --quiet --check "$w/outer_sources.sha256"
export PYTHONPATH="$outer:$p/cifar100_partition_weights_20261203:$p/cifar100_probcover_heads_20261202:$p/cifar100_broadcast_margin_20261129/sparse:$src:$p/vast_followup_20261024/runtime_deps:$p/vast_expanded_20261019/runtime_deps"
export PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=3 OPENBLAS_NUM_THREADS=3 MKL_NUM_THREADS=3
cd "$src"
exec "$p/daphna_lab/.venv-vast/bin/python" -u "$w/inner.py" "$@"
