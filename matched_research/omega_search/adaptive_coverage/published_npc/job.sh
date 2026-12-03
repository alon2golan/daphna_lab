#!/bin/bash
set -euo pipefail
p=/cs/labs/daphna/tomn/projects
study=$p/cifar100_npc_acquisition_heads_20261203
original=$p/cifar100_probcover_heads_20261202
src=$p/cifar100_herding_20261119/source
export PYTHONPATH="$original:$src:$p/vast_followup_20261024/runtime_deps:$p/vast_expanded_20261019/runtime_deps"
export PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2
export MPLCONFIGDIR="$study/mpl_cache"
cd "$src"
if [[ $1 == collect ]]; then
    exec /usr/bin/python3 "$study/export.py"
fi
exec "$p/daphna_lab/.venv-vast/bin/python" -u "$study/evaluate_npc.py" "$@"
