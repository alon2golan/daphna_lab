#!/bin/bash
set -euo pipefail
cd "$(dirname "$0")"
export SLURM_CONF=/vol/slurm/phoenix/slurm.conf PATH=/vol/slurm/phoenix/bindir/bin:$PATH
exec 9>submit.lock
flock -x 9
opts=(--parsable -p short --kill-on-invalid-dep=yes --chdir=/tmp --nodelist=arion-02 --gres=gpu:a10:1 -c 3 --mem=28G -t 06:00:00)
for bank in simclr imagenet50; do
 for c in asym20 asym30 asym40 asym50; do test -s "exports/$bank/$c.json"; done
 if [[ ! -s $bank/expanded_native.id ]]; then
   sbatch "${opts[@]}" --array=0-3%2 -J 'rel-u-all14' -o "$PWD/$bank/expanded-%A_%a.log" \
     --wrap="cd '$PWD' && CONTROL_DRIVER=expand.py bash job.sh $bank \$SLURM_ARRAY_TASK_ID" > "$bank/expanded_native.id"
 fi
 echo "$bank $(cat "$bank/expanded_native.id")"
done
