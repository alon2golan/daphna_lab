#!/usr/bin/env bash
set -euo pipefail
p=/cs/labs/daphna/tomn/projects
w=$p/prototype_fresh_draws_20261211
official=$p/cifar_matched_npc_20261127
export OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 PYTHONDONTWRITEBYTECODE=1
export TMPDIR="$(mktemp -d /dev/shm/npc.XXXXXXXX)"
export MPLCONFIGDIR="$w/scratch/${SLURM_JOB_ID:-manual}_${SLURM_ARRAY_TASK_ID:-0}/mpl"
mkdir -p "$MPLCONFIGDIR"
cd "$w"
runtime="$p/vast_followup_20261024/runtime_deps:$p/vast_expanded_20261019/runtime_deps"
if [[ $1 == prepare ]]; then
    export PYTHONPATH="$p/cifar100_herding_20261119/source:$runtime"
else
    export PYTHONPATH="$official/source:$official/runtime_deps:$runtime"
fi
exec "$p/daphna_lab/.venv-vast/bin/python" -u "$w/run.py" "$@"
