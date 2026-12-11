#!/usr/bin/env bash
set -euo pipefail
base=/cs/labs/daphna/tomn/projects
here="$base/graph_variance_weight_20261211"
src="$base/cifar100_herding_20261119/source"
export PYTHONPATH="$base/prototype_transfer_20261211:$src:$base/cifar_matched_npc_20261127/active_learning_with_label_noise-733651bb0943a96392895103eb2ffc4e99a7c7d1/deep-al:$base/cifar_matched_npc_20261127/source:$base/cifar_matched_npc_20261127/runtime_deps:$base/vast_followup_20261024/runtime_deps:$base/vast_expanded_20261019/runtime_deps"
export PYTHONDONTWRITEBYTECODE=1 OPENBLAS_NUM_THREADS=3 MKL_NUM_THREADS=3 OMP_NUM_THREADS=3
export MPLCONFIGDIR="$here/$1/mpl"
mkdir -p "$MPLCONFIGDIR"
cd "$src"
exec "$base/daphna_lab/.venv-vast/bin/python" -u "$here/order.py" "$1"
