#!/usr/bin/env bash
set -euo pipefail
here=/cs/labs/daphna/tomn/projects/hierarchy_coverage_20261212
p=/cs/labs/daphna/tomn/projects
src="$p/cifar100_herding_20261119/source"
export TMPDIR="$(mktemp -d /tmp/hierarchy.XXXXXXXX)" PYTHONDONTWRITEBYTECODE=1 MPLCONFIGDIR="$here/logs/mpl"
export OPENBLAS_NUM_THREADS=${SLURM_CPUS_PER_TASK:-3} OMP_NUM_THREADS=${SLURM_CPUS_PER_TASK:-3} MKL_NUM_THREADS=${SLURM_CPUS_PER_TASK:-3}
export PYTHONPATH="$p/prototype_transfer_20261211:$p/covherding_consensus_target_20261211:$p/covherding_balanced_coverage_20261211:$p/imagenet50_covsplit_20261208:$p/cifar100_covsplit_20261208:$p/cifar100_uncertain_uncovered_20261203:$src:$p/cifar_matched_npc_20261127/active_learning_with_label_noise-733651bb0943a96392895103eb2ffc4e99a7c7d1/deep-al:$p/cifar_matched_npc_20261127/source:$p/cifar_matched_npc_20261127/runtime_deps:$p/vast_followup_20261024/runtime_deps:$p/vast_expanded_20261019/runtime_deps"
cd "$src"
program=$1; shift
exec "$p/daphna_lab/.venv-vast/bin/python" -u "$here/$program" "$@"
