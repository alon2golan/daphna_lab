#!/bin/bash
set -euo pipefail
cd "$(dirname "$0")"
export SLURM_CONF=/vol/slurm/phoenix/slurm.conf PATH=/vol/slurm/phoenix/bindir/bin:$PATH
o=(--parsable -p short --kill-on-invalid-dep=yes --exclude='creek-[01-04],dumfries-[004-010],binky-[01-05],gringolet-[02-03],wadi-04,incitatus-02' -c 3 --mem=28G --gres=gg:g0:1,vmem:12g -t 10:00:00)
for b in "$@"; do
 if [[ ! -s fresh/full-replay-$b.id ]]; then sbatch "${o[@]}" -J "u-replay-$b" -o "fresh/full-replay-$b-%j.log" --wrap="CONTROL_DRIVER=fresh_full.py bash job.sh $b" >fresh/full-replay-$b.id; fi
 if [[ ! -s fresh/full-fit-$b.id ]]; then
 sbatch "${o[@]}" --nice=150 --array=0-7%2 --dependency="afterok:$(cat fresh/full-replay-$b.id)" -J "full-u-$b" -o "fresh/full-$b-%A_%a.log" --wrap="set -- '2026121201 sym20' '2026121202 sym20' '2026121201 sym30' '2026121202 sym30' '2026121201 sym40' '2026121202 sym40' '2026121201 sym50' '2026121202 sym50'; shift \"\$SLURM_ARRAY_TASK_ID\"; CONTROL_DRIVER=fresh.py bash job.sh --method uherding $b \$1" >fresh/full-fit-$b.id
 fi
 echo "$b $(cat fresh/full-replay-$b.id) $(cat fresh/full-fit-$b.id)"
done
