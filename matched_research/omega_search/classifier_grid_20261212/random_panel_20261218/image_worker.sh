#!/usr/bin/env bash
set -euo pipefail
p=/cs/labs/daphna/tomn/projects
work="$SLURM_SUBMIT_DIR"
src="$p/cifar100_herding_20261119/source"
export PYTHONDONTWRITEBYTECODE=1 OPENBLAS_NUM_THREADS="${SLURM_CPUS_PER_TASK:-3}" OMP_NUM_THREADS="${SLURM_CPUS_PER_TASK:-3}" MKL_NUM_THREADS="${SLURM_CPUS_PER_TASK:-3}"
export MPLCONFIGDIR="$work/logs/mpl" TMPDIR="$(mktemp -d /dev/shm/npc-grid.XXXXXXXX)"
export PYTHONPATH="$p/prototype_transfer_20261211:$p/covherding_consensus_target_20261211:$p/covherding_balanced_coverage_20261211:$p/imagenet50_covsplit_20261208:$p/cifar100_covsplit_20261208:$p/cifar100_uncertain_uncovered_20261203:$src:$p/cifar_matched_npc_20261127/active_learning_with_label_noise-733651bb0943a96392895103eb2ffc4e99a7c7d1/deep-al:$p/cifar_matched_npc_20261127/source:$p/cifar_matched_npc_20261127/runtime_deps:$p/vast_followup_20261024/runtime_deps:$p/vast_expanded_20261019/runtime_deps"
mkdir -p "$MPLCONFIGDIR"
cd "$src"
export PYTHONPATH="$work:$p/itai_classifier_20261215:$p/neighbour_10000_20261215:$p/random_byol_25000_20261218:$PYTHONPATH:$p/neighbour_ablation_20261215"
py="$p/daphna_lab/.venv-vast/bin/python"
trap 'rmdir "$TMPDIR" 2>/dev/null || true' EXIT
export PYTHONPATH="$work:$p/itai_classifier_20261215:$p/neighbour_10000_20261215:$src:$p/vast_expanded_20261019/runtime_deps:$p/vast_followup_20261024/runtime_deps"
"$py" -u "$work/image_control.py" "${SLURM_ARRAY_TASK_ID:--1}"
