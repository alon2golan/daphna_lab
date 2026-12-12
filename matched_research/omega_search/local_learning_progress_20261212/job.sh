#!/usr/bin/env bash
set -euo pipefail
p=/cs/labs/daphna/tomn/projects
src="$p/cifar100_herding_20261119/source"
export MPLCONFIGDIR="${SLURM_TMPDIR:-/tmp}/mpl-progress" PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2
export PYTHONPATH="$p/prototype_transfer_20261211:$p/covherding_consensus_target_20261211:$p/covherding_balanced_coverage_20261211:$p/imagenet50_covsplit_20261208:$p/cifar100_covsplit_20261208:$p/cifar100_uncertain_uncovered_20261203:$src:$p/cifar_matched_npc_20261127/active_learning_with_label_noise-733651bb0943a96392895103eb2ffc4e99a7c7d1/deep-al:$p/cifar_matched_npc_20261127/source:$p/cifar_matched_npc_20261127/runtime_deps:$p/vast_followup_20261024/runtime_deps:$p/vast_expanded_20261019/runtime_deps"
cd "$src"
if [[ "$1" == acquire || "$1" == fit ]]; then
    export TMPDIR="$(mktemp -d /dev/shm/progress.XXXXXXXX)"
    exec "$p/daphna_lab/.venv-vast/bin/python" -u "$p/local_learning_progress_20261212/acquire.py" "$@"
fi
exec "$p/daphna_lab/.venv-vast/bin/python" -u "$p/local_learning_progress_20261212/diagnostic.py" "$1"
