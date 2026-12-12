#!/bin/bash
set -euo pipefail
cd "$(dirname "$0")"
export SLURM_CONF=/vol/slurm/phoenix/slurm.conf PATH=/vol/slurm/phoenix/bindir/bin:$PATH
exec 9>lock
flock -x 9
src=../prototype_stl10_20261211
for f in orders authors_maxherding.npy source_replay.json; do
    test -e "$src/$f"
    if [[ ! -e $f ]]; then ln -s "$src/$f" "$f"; fi
    test "$f" -ef "$src/$f"
done
if [[ ! -s stl.id ]]; then
    sbatch --parsable -p short --nice=150 -c 3 --gres=gpu:a10:1 --mem=12G --chdir=/tmp -t 01:00:00 \
      --array=0,1,2,4%2 -J grid-stl -o "$PWD/fit-%A_%a.log" --wrap="bash '$PWD/job.sh' \$SLURM_ARRAY_TASK_ID" >stl.id
fi
echo "STL-10 $(cat stl.id)"
# Fit the ten remaining budgets only for the radius-tuned plain baseline.
# Wait for the corresponding four screening budgets to finish before opening its output.
for bank in byol imagenet50; do
    src=$PWD/../radius_winners_20261212
    test -s "$src/$bank/screen.id"
    last=27
    [[ $bank != imagenet50 ]] || last=24
    if [[ ! -s $bank.id ]]; then
        sbatch --parsable -p short --nice=800 --dependency="aftercorr:$(cat "$src/$bank/screen.id")" --kill-on-invalid-dep=yes \
          -c 3 --gres=gpu:a10:1 --mem=16G --chdir=/tmp -t 02:00:00 --array="0-$last:3%2" \
          -J grid-radius -o "$PWD/$bank-%A_%a.log" --wrap="bash '$src/job.sh' full $bank \$SLURM_ARRAY_TASK_ID" > "$bank.id"
    fi
    echo "$bank $(cat "$bank.id")"
done
