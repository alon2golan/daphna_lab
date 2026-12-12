#!/bin/bash
set -euo pipefail
p=/cs/labs/daphna/tomn/projects
r=$p/graph_variance_weight_20261211/released_controls
src=$p/cifar100_herding_20261119/source
short=$(mktemp -d "/tmp/ru.${UID}.XXXXXX")
if [[ ${CONTROL_DRIVER:-control.py} == expand.py ]]; then
    # DataLoader workers create Unix sockets and unlink their temporary files.
    # Local storage avoids NFS finalizer errors. Model outputs live in full_native.
    export TMPDIR="$short"
else
    tmpbase="$r/tmp/${SLURM_JOB_ID:-manual}"
    mkdir -p "$tmpbase"
    ln -s "$tmpbase" "$short/t"
    export TMPDIR="$short/t"
fi
export OMP_NUM_THREADS=3 MKL_NUM_THREADS=3 OPENBLAS_NUM_THREADS=3 PYTHONDONTWRITEBYTECODE=1 MPLCONFIGDIR="$r/tmp/mpl"
export PYTHONPATH="$p/prototype_paper_controls_20261211:$p/prototype_transfer_20261211:$p/covherding_consensus_target_20261211:$p/covherding_balanced_coverage_20261211:$p/covherding_uncertainty_curve_20261211:$p/imagenet50_covsplit_20261208:$p/cifar100_covsplit_20261208:$p/cifar100_uncertain_uncovered_20261203:$src:$p/cifar_matched_npc_20261127/active_learning_with_label_noise-733651bb0943a96392895103eb2ffc4e99a7c7d1/deep-al:$p/cifar_matched_npc_20261127/source:$p/cifar_matched_npc_20261127/runtime_deps:$p/vast_followup_20261024/runtime_deps:$p/vast_expanded_20261019/runtime_deps"
cd "$src"
exec "$p/daphna_lab/.venv-vast/bin/python" -u "$r/${CONTROL_DRIVER:-control.py}" "$@"
