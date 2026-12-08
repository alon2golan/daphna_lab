#!/bin/bash
set -euo pipefail
p=/cs/labs/daphna/tomn/projects
official=$p/cifar_matched_npc_20261127
work=$p/cifar100_covsplit_20261208/npc_code
export PYTHONPATH="$p/cifar100_published_controls_45k_20261129/code:$official/source:$official/runtime_deps:$p/vast_followup_20261024/runtime_deps:$p/vast_expanded_20261019/runtime_deps"
export PYTHONDONTWRITEBYTECODE=1 OPENBLAS_NUM_THREADS=2 OMP_NUM_THREADS=2 MKL_NUM_THREADS=2
export MPLCONFIGDIR="$work/mpl_cache"
exec "$p/daphna_lab/.venv-vast/bin/python" -u "$work/npc_transfer.py" "$@"
