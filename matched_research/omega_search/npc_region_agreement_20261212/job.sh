#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
p=/cs/labs/daphna/tomn/projects
base="$p/cifar_matched_npc_20261127"
export TMPDIR="$(mktemp -d /dev/shm/npcagree.XXXXXXXX)" MPLCONFIGDIR="${SLURM_TMPDIR:-/tmp}/mpl-npc-${SLURM_JOB_ID:-manual}"
export PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=3 OPENBLAS_NUM_THREADS=3 MKL_NUM_THREADS=3
runtime="$p/vast_followup_20261024/runtime_deps:$p/vast_expanded_20261019/runtime_deps"
export PYTHONPATH="$base/source:$base/active_learning_with_label_noise-733651bb0943a96392895103eb2ffc4e99a7c7d1/deep-al:$base/runtime_deps:$runtime"
exec "$p/daphna_lab/.venv-vast/bin/python" -u run.py "$@"
