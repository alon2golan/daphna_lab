#!/bin/bash
set -euo pipefail
cd "$(dirname "$0")"
export PATH=/vol/slurm/phoenix/bindir/bin:$PATH SLURM_CONF=/vol/slurm/phoenix/slurm.conf
selector=${TRANSFER_SELECTOR:-local_ball}
case "$selector" in local_ball|density_vote|radius_outer_bootstrap_exp|radius_outer_bootstrap_log) ;; *) exit 2 ;; esac
expected=/cs/labs/daphna/tomn/projects/cifar100_${selector}_20261211/transfer
[[ $PWD == "$expected" ]] || { echo "Stage runner under $expected" >&2; exit 2; }
for bank in "${@}"; do
    mkdir -p "$bank"
    run="TRANSFER_SELECTOR=$selector bash $PWD/job.sh $bank"
    args=(--parsable -p short --chdir="$PWD/$bank" --exclude='incitatus-02,drape-02,gringolet-02,creek-01,dumfries-[004-010],binky-[01-05]' --kill-on-invalid-dep=yes)
    sel=$(sbatch "${args[@]}" --mem=36G -c 4 -t 04:00:00 -J "$selector-$bank" -o 'order-%j.log' --wrap="$run prepare")
    dependency="afterok:$sel"
    if [[ $selector == radius_outer_bootstrap_* ]]; then
        prep=$sel
        sel=$(sbatch "${args[@]}" --dependency="afterok:$prep" --array=0-9%5 -c 3 --mem=24G -t 04:00:00 -J "curve-order-$bank" -o 'order-%A_%a.log' --wrap="$run select \"\$SLURM_ARRAY_TASK_ID\"")
        dependency="aftercorr:$sel"
        echo "$bank linear_replay=$prep"
    fi
    fit=$(sbatch "${args[@]}" --dependency="$dependency" --array=0-9%5 --gres=gg:g0:1,vmem:8g --mem=16G -c 3 -t 04:00:00 -J "$selector-fit-$bank" -o 'fit-%A_%a.log' --wrap="$run fit \"\$SLURM_ARRAY_TASK_ID\"")
    out=$(sbatch "${args[@]}" --dependency="afterok:$fit" --mem=5G -c 1 -t 00:30:00 -J "$selector-out-$bank" -o 'collect-%j.log' --wrap="$run collect")
    echo "$bank order=$sel fit=$fit export=$out"
done
