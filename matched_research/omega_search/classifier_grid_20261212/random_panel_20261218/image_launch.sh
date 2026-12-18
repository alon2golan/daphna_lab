#!/bin/bash
set -euo pipefail
export SLURM_CONF=/vol/slurm/phoenix/slurm.conf PATH=/vol/slurm/phoenix/bindir/bin:$PATH
exec 9>logs/launch.lock
flock -x 9
base=(--parsable -p short -c 1 --nice=300 --exclude='arion-02,wadi-05,gringolet-05,creek-[01-02],dumfries-[004-010],binky-[01-05],gringolet-[02-03],incitatus-02,wadi-04')
if [[ ! -s logs/imageprep.id ]];then
    sbatch "${base[@]}" -J rand-imageprep --mem=9G -t 04:00:00 -o "$PWD/logs/imageprep-%j.log" image_worker.sh >logs/imageprep.id
fi
if [[ ! -s logs/imagefit.id ]];then
    sbatch "${base[@]}" -J rand-imagefit --mem=12G -t 12:00:00 --array=0-323%3 --gres=gg:g0:1,vmem:12g \
        --dependency="afterok:$(cat logs/imageprep.id)" --kill-on-invalid-dep=yes -o "$PWD/logs/imagefit-%A_%a.log" image_worker.sh >logs/imagefit.id
fi
cat logs/imageprep.id logs/imagefit.id
