#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
p=/cs/labs/daphna/tomn/projects
base="$p/cifar_matched_npc_20261127"
export TMPDIR="$(mktemp -d /tmp/npc-cov.XXXXXXXX)" MPLCONFIGDIR="${SLURM_TMPDIR:-/tmp}/mpl-npc-cov-${SLURM_JOB_ID:-verify}"
export PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=3 OPENBLAS_NUM_THREADS=3 MKL_NUM_THREADS=3
runtime="$p/vast_followup_20261024/runtime_deps:$p/vast_expanded_20261019/runtime_deps"
up="$base/active_learning_with_label_noise-733651bb0943a96392895103eb2ffc4e99a7c7d1/deep-al"
export PYTHONPATH="$base/source:$up:$base/runtime_deps:$runtime"
py="$p/daphna_lab/.venv-vast/bin/python"
if [[ $1 == verify ]]; then
    "$py" test_intervention.py "$up/pycls/al/npc.py"
    "$py" -c 'import run, intervention; print("Checked paired runner and transfer dependency")'
    exit
fi
read -r bank case_name radius < <(sed -n "$(($1+1))p" tasks.txt)
for arm in unit discount;do
    csv="r${radius#0.}/$bank/$arm/scores/$case_name.csv"
    if [[ ! -s $csv ]];then
        "$py" -u run.py "$bank" "$case_name" "$arm" "$radius"
    fi
    test -s "$csv"
done
"$py" export_pairs.py "$bank" "$case_name" "$radius"
