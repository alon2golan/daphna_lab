#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
export SLURM_CONF=/vol/slurm/phoenix/slurm.conf PATH=/vol/slurm/phoenix/bindir/bin:$PATH
exec 9>extension.lock
flock -x 9
common=(--parsable -p short --nice=90 --kill-on-invalid-dep=yes --chdir=/tmp -c 3 --mem=18G)
dep=()
for bank in byol simclr; do
    if [[ ! -s "$bank/full.id" ]]; then
        sbatch "${common[@]}" --dependency="afterok:$(cat "$bank/fit.id")" --array=10-19%3 --gres=gpu:a10:1 \
            -t 04:00:00 -J agree-full -o "$PWD/$bank/full-%A_%a.log" --wrap="bash '$PWD/job.sh' full $bank \$SLURM_ARRAY_TASK_ID" > "$bank/full.id"
    fi
    if [[ ! -s "$bank/fresh-prepare.id" ]]; then
        sbatch "${common[@]}" -t 00:30:00 -J agree-draw -o "$PWD/$bank/fresh-%j.log" \
            --wrap="bash '$PWD/job.sh' fresh-prepare $bank" > "$bank/fresh-prepare.id"
    fi
    dep+=("$(cat "$bank/fresh-prepare.id")")
    echo "$bank full=$(cat "$bank/full.id") fresh inputs=$(cat "$bank/fresh-prepare.id")"
done
mkdir -p confirmation
if [[ ! -s confirmation/fit.id ]]; then
    sbatch "${common[@]}" --dependency="afterok:${dep[0]}:${dep[1]}" --array=0-15%4 --gres=gpu:a10:1 \
        -t 02:30:00 -J agree-fresh -o "$PWD/confirmation/fit-%A_%a.log" \
        --wrap="bash '$PWD/job.sh' fresh-fit \$SLURM_ARRAY_TASK_ID" > confirmation/fit.id
fi
echo "two new noise draws: $(cat confirmation/fit.id)"
