#!/bin/bash
set -euo pipefail
export SLURM_CONF=/vol/slurm/phoenix/slurm.conf PATH=/vol/slurm/phoenix/bindir/bin:$PATH
mkdir -p logs
exec 9>logs/submit.lock
flock -x 9
name=${3:-$1}
file=logs/$name.id
if [[ ! -s "$file" ]];then
 sbatch --parsable -p short -c 3 --mem=13G -t 00:50:00 -J "abl-$name" --array="$2" \
 --gres=gg:g0:1,vmem:12g --exclude='creek-[01-02],dumfries-[004-010],binky-[01-05],gringolet-[02-03],incitatus-02,wadi-04' \
 -o "$PWD/logs/$name-%A_%a.log" job.sh "$1" > "$file"
fi
cat "$file"
