#!/usr/bin/env bash
set -euo pipefail
export SLURM_CONF=/vol/slurm/phoenix/slurm.conf PATH=/vol/slurm/phoenix/bindir/bin:$PATH
exec 9>logs/submit.lock
flock -x 9
upstream=$(cat logs/selection.id)
for mode in panel mlp; do
    args=()
    if [[ "$mode" == mlp ]];then args=(--gres=gg:g0:1,vmem:12g);fi
    if [[ ! -s logs/$mode.id ]];then
        sbatch --parsable -p short -c 2 --mem=15G -t 16:00:00 -J "img-npc-$mode" --array=0-24%4 \
          --dependency=aftercorr:"$upstream" --kill-on-invalid-dep=yes "${args[@]}" \
          --exclude='creek-[01-02],dumfries-[004-010],binky-[01-05],gringolet-[02-03],incitatus-02,wadi-04' \
          -o "$PWD/logs/$mode-%A_%a.log" score.sh score_new "$mode" >logs/"$mode".id
    fi
    echo "$mode $(cat logs/$mode.id)"
done
