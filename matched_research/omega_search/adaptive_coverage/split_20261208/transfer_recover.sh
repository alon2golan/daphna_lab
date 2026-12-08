#!/bin/bash
# Retry the experimental orders that failed at post-selection label verification.
set -euo pipefail
cd "$(dirname "$0")"
export PATH=/vol/slurm/phoenix/bindir/bin:$PATH SLURM_CONF=/vol/slurm/phoenix/slurm.conf
bank=$1
opts=(--parsable -p short --chdir="$PWD/$bank" --exclude='gringolet-02,creek-01,dumfries-[004-010],binky-[01-05]' --kill-on-invalid-dep=yes)
run="bash $PWD/transfer_job.sh $bank"
if [[ $bank == *_literal ]]; then
    indices=0-49
else
    arr=()
    for ((i=0;i<200;i++)); do if (( i%20>=8 )); then arr+=("$i"); fi; done
    indices=$(IFS=,; echo "${arr[*]}")
fi
sel=$(sbatch "${opts[@]}" --array="$indices%8" -c 3 --mem=26G -t 05:00:00 -J recover-order -o 'order-%A_%a.log' --wrap="$run select \"\$SLURM_ARRAY_TASK_ID\"")
fit=$(sbatch "${opts[@]}" --array="$indices%5" --dependency="aftercorr:$sel" --gres=gg:g0:1,vmem:8g --mem=18G -c 3 -t 05:00:00 -J recover-fit -o 'fit-%A_%a.log' --wrap="$run fit \"\$SLURM_ARRAY_TASK_ID\"")
final=$(sbatch "${opts[@]}" --dependency="afterok:$fit" -c 2 --mem=8G -t 00:30:00 -J recover-export -o 'export-%j.log' --wrap="$run collect")
echo "$bank select=$sel fit=$fit export=$final"
