#!/bin/bash
set -euo pipefail
cd "$(dirname "$0")"
export PATH=/vol/slurm/phoenix/bindir/bin:$PATH SLURM_CONF=/vol/slurm/phoenix/slurm.conf
bank=$1
work=$PWD/${bank}_literal
mkdir -p "$work"
geometry=$(cat "$bank/transfer-prep-id")
opts=(--parsable -p short --chdir="$work" --exclude='gringolet-02,creek-01,dumfries-[004-010],binky-[01-05]' --kill-on-invalid-dep=yes)
run="bash $PWD/transfer_job.sh ${bank}_literal"
prep=$(sbatch "${opts[@]}" --dependency="afterok:$geometry" --mem=12G -c 2 -t 00:30:00 -J literal-input -o 'prep-%j.log' --wrap="$run prepare")
sel=$(sbatch "${opts[@]}" --dependency="afterok:$prep" --array=0-49%5 --mem=26G -c 3 -t 05:00:00 -J literal-select -o 'order-%A_%a.log' --wrap="$run select \"\$SLURM_ARRAY_TASK_ID\"")
fit=$(sbatch "${opts[@]}" --dependency="aftercorr:$sel" --array=0-49%4 --gres=gg:g0:1,vmem:8g --mem=18G -c 3 -t 05:00:00 -J literal-fit -o 'fit-%A_%a.log' --wrap="$run fit \"\$SLURM_ARRAY_TASK_ID\"")
out=$(sbatch "${opts[@]}" --dependency="afterok:$fit" --mem=8G -c 2 -t 00:30:00 -J literal-out -o 'export-%j.log' --wrap="$run collect")
echo "$bank literal prep=$prep order=$sel fit=$fit export=$out"
