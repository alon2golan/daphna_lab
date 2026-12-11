#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
export SLURM_CONF=/vol/slurm/phoenix/slurm.conf PATH=/vol/slurm/phoenix/bindir/bin:$PATH
for b in "$@"; do
 [[ $b != imagenet50 || -s image_draws.json ]]
 mkdir -p fresh
 if [[ ! -s "fresh/$b.id" ]]; then
   # Prioritize 20,30,40% for both annotation draws, then 50%.
   sbatch --parsable -p short --exclude='creek-[01-04],dumfries-[004-010],binky-[01-05],gringolet-02,incitatus-02' -c 3 --mem=28G --gres=gg:g0:1,vmem:12g -t 10:00:00 --array=0-7%3 -J "fresh-u-$b" -o "fresh/$b-%A_%a.log" --wrap="set -- '2026121201 sym20' '2026121202 sym20' '2026121201 sym30' '2026121202 sym30' '2026121201 sym40' '2026121202 sym40' '2026121201 sym50' '2026121202 sym50'; shift \"\$SLURM_ARRAY_TASK_ID\"; CONTROL_DRIVER=fresh.py bash job.sh $b \$1" >"fresh/$b.id"
 fi
 echo "$b $(cat "fresh/$b.id")"
done
