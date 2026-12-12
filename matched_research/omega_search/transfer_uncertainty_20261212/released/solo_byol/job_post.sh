#!/usr/bin/env bash
set -euo pipefail
p=/cs/labs/daphna/tomn/projects
r=$p/transfer_uncertainty_20261212/released
src=$p/cifar100_herding_20261119/source
tmpdir=$(mktemp -d "/tmp/transferpost.${UID}.XXXXXX")
trap 'rmdir "$tmpdir" 2>/dev/null || true' EXIT
export TMPDIR="$tmpdir" OMP_NUM_THREADS=${SLURM_CPUS_PER_TASK:-2} MKL_NUM_THREADS=${SLURM_CPUS_PER_TASK:-2} OPENBLAS_NUM_THREADS=${SLURM_CPUS_PER_TASK:-2} PYTHONDONTWRITEBYTECODE=1 MPLCONFIGDIR="$r/mpl"
export PYTHONPATH="$p/prototype_paper_controls_20261211:$p/prototype_transfer_20261211:$p/covherding_consensus_target_20261211:$p/covherding_balanced_coverage_20261211:$p/covherding_uncertainty_curve_20261211:$p/imagenet50_covsplit_20261208:$p/cifar100_covsplit_20261208:$p/cifar100_uncertain_uncovered_20261203:$src:$p/cifar_matched_npc_20261127/active_learning_with_label_noise-733651bb0943a96392895103eb2ffc4e99a7c7d1/deep-al:$p/cifar_matched_npc_20261127/source:$p/cifar_matched_npc_20261127/runtime_deps:$p/vast_followup_20261024/runtime_deps:$p/vast_expanded_20261019/runtime_deps"
cd "$src"
"$p/daphna_lab/.venv-vast/bin/python" -u "$r/solo_byol/cert_post.py" "$@"
