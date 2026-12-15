#!/bin/bash
set -euo pipefail
p=/cs/labs/daphna/tomn/projects
r=$p/cov_closer_u_20261215
src=$p/cifar100_herding_20261119/source
tmpbase="$r/tmp/${SLURM_JOB_ID:-manual}"
mkdir -p "$tmpbase"
short=$(mktemp -d "/tmp/pc.${UID}.XXXXXX")
ln -s "$tmpbase" "$short/t"
export TMPDIR="$short/t" OMP_NUM_THREADS=3 MKL_NUM_THREADS=3 OPENBLAS_NUM_THREADS=3 PYTHONDONTWRITEBYTECODE=1 MPLCONFIGDIR="$r/tmp/mpl"
mkdir -p "$TMPDIR"
export PYTHONPATH="$p/prototype_transfer_20261211:$p/covherding_consensus_target_20261211:$p/imagenet50_covsplit_20261208:$p/cifar100_covsplit_20261208:$p/cifar100_uncertain_uncovered_20261203:$src:$p/cifar_matched_npc_20261127/active_learning_with_label_noise-733651bb0943a96392895103eb2ffc4e99a7c7d1/deep-al:$p/cifar_matched_npc_20261127/source:$p/cifar_matched_npc_20261127/runtime_deps:$p/vast_followup_20261024/runtime_deps:$p/vast_expanded_20261019/runtime_deps"
cd "$src"
python_bin="$p/daphna_lab/.venv-vast/bin/python"
if [[ "$1" == verify ]]; then
    "$python_bin" -u "$r/run.py" verify
else
    for method in released_uherding uherding; do
        "$python_bin" -u "$r/run.py" "$1" "$method"
    done
fi
