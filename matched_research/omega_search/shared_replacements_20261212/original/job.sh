#!/usr/bin/env bash
set -euo pipefail
p=/cs/labs/daphna/tomn/projects
work="$p/shared_replacements_20261212/original"
src="$p/cifar100_herding_20261119/source"
export PYTHONDONTWRITEBYTECODE=1 OPENBLAS_NUM_THREADS="${SLURM_CPUS_PER_TASK:-3}" OMP_NUM_THREADS="${SLURM_CPUS_PER_TASK:-3}" MKL_NUM_THREADS="${SLURM_CPUS_PER_TASK:-3}"
export MPLCONFIGDIR="$work/mpl" TMPDIR="$(mktemp -d /dev/shm/shared.XXXXXXXX)"
export PYTHONPATH="$p/prototype_transfer_20261211:$p/covherding_consensus_target_20261211:$p/covherding_balanced_coverage_20261211:$p/imagenet50_covsplit_20261208:$p/cifar100_covsplit_20261208:$p/cifar100_uncertain_uncovered_20261203:$src:$p/cifar_matched_npc_20261127/active_learning_with_label_noise-733651bb0943a96392895103eb2ffc4e99a7c7d1/deep-al:$p/cifar_matched_npc_20261127/source:$p/cifar_matched_npc_20261127/runtime_deps:$p/vast_followup_20261024/runtime_deps:$p/vast_expanded_20261019/runtime_deps"
mkdir -p "$MPLCONFIGDIR"
cd "$src"
if [[ "$1" == explain ]]; then
    exec "$p/daphna_lab/.venv-vast/bin/python" -u "$work/first_choice.py"
fi
if [[ "$1" == intervals ]]; then
    exec "$p/daphna_lab/.venv-vast/bin/python" -u "$work/clean_intervals.py" "$2"
fi
exec "$p/daphna_lab/.venv-vast/bin/python" -u "$work/transfer.py" "$@"
