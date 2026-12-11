#!/usr/bin/env bash
set -eu -o pipefail
p=/cs/labs/daphna/tomn/projects
w=$p/npc_two_masks_20261211
official=$p/cifar_matched_npc_20261127
export PYTHONPATH="$official/source:$official/runtime_deps:$p/vast_followup_20261024/runtime_deps:$p/vast_expanded_20261019/runtime_deps"
export OPENBLAS_NUM_THREADS=2 MKL_NUM_THREADS=2 OMP_NUM_THREADS=2 PYTHONDONTWRITEBYTECODE=1 MPLCONFIGDIR="$w/mpl_cache_$1"
export TMPDIR="$w/scratch/${SLURM_JOB_ID:-manual}_$1"
mkdir -p "$TMPDIR"
exec "$p/daphna_lab/.venv-vast/bin/python" -u "$w/run.py" "$1"
