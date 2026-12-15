#!/usr/bin/env bash
set -euo pipefail
export SLURM_CONF=/vol/slurm/phoenix/slurm.conf PATH=/vol/slurm/phoenix/bindir/bin:$PATH
mkdir -p logs/mpl
exec 9>logs/submit.lock
flock -x 9
if [[ ! -s logs/selection.id ]];then
 sbatch --parsable -p short -c 2 --mem=15G -t 16:00:00 -J img-npc-filter --array=0-24%6 \
   --gres=gg:g0:1,vmem:12g --exclude='creek-[01-02],dumfries-[004-010],binky-[01-05],gringolet-[02-03],incitatus-02,wadi-04' \
   -o "$PWD/logs/select-%A_%a.log" run.sh >logs/selection.id
fi
cat logs/selection.id
