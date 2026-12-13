#!/usr/bin/env bash
set -euo pipefail
here=/cs/labs/daphna/tomn/projects/transfer_weight_20261213
p=/cs/labs/daphna/tomn/projects
src="$p/cifar100_herding_20261119/source"
export TMPDIR="$(mktemp -d /tmp/co_coverage.XXXXXXXX)" PYTHONDONTWRITEBYTECODE=1 MPLCONFIGDIR="$here/logs/mpl"
export OPENBLAS_NUM_THREADS=3 OMP_NUM_THREADS=3 MKL_NUM_THREADS=3
export PYTHONPATH="$p/prototype_transfer_20261211:$p/covherding_consensus_target_20261211:$p/covherding_balanced_coverage_20261211:$p/imagenet50_covsplit_20261208:$p/cifar100_covsplit_20261208:$p/cifar100_uncertain_uncovered_20261203:$src:$p/cifar_matched_npc_20261127/active_learning_with_label_noise-733651bb0943a96392895103eb2ffc4e99a7c7d1/deep-al:$p/cifar_matched_npc_20261127/source:$p/cifar_matched_npc_20261127/runtime_deps:$p/vast_followup_20261024/runtime_deps:$p/vast_expanded_20261019/runtime_deps"
cd "$src"
entry="$1"; shift
if [[ "$entry" =~ ^(stress|blend|followup|exact|pairweight|vote|votefull|votemore|votelast|opportunity|oppfull|oppmore|rivals|rivalfull|committee|commmax|commfull|quadratic|quadfull|validu|multiclass|releasecheck|releasefix|releasemore)$ ]];then export PYTHONPATH="$p/prototype_paper_controls_20261211:$p/covherding_uncertainty_curve_20261211:$PYTHONPATH";fi
exec "$p/daphna_lab/.venv-vast/bin/python" -u "$here/$entry.py" "$@"
