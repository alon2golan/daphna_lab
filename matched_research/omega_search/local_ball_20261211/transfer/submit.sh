#!/bin/bash
set -euo pipefail
cd "$(dirname "$0")"
export PATH=/vol/slurm/phoenix/bindir/bin:$PATH SLURM_CONF=/vol/slurm/phoenix/slurm.conf
for bank in "${@}"; do
    mkdir -p "$bank"
    run="bash $PWD/job.sh $bank"
    args=(--parsable -p short --chdir="$PWD/$bank" --exclude='drape-02,gringolet-02,creek-01,dumfries-[004-010],binky-[01-05]' --kill-on-invalid-dep=yes)
    sel=$(sbatch "${args[@]}" --mem=36G -c 4 -t 04:00:00 -J "lb-$bank" -o 'order-%j.log' --wrap="$run prepare")
    fit=$(sbatch "${args[@]}" --dependency="afterok:$sel" --array=0-9%5 --gres=gg:g0:1,vmem:8g --mem=16G -c 3 -t 04:00:00 -J "lb-fit-$bank" -o 'fit-%A_%a.log' --wrap="$run fit \"\$SLURM_ARRAY_TASK_ID\"")
    out=$(sbatch "${args[@]}" --dependency="afterok:$fit" --mem=5G -c 1 -t 00:30:00 -J "lb-out-$bank" -o 'collect-%j.log' --wrap="$run collect")
    echo "$bank order=$sel fit=$fit export=$out"
done
