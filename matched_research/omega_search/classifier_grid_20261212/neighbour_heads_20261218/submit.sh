#!/bin/bash
set -euo pipefail
export SLURM_CONF=/vol/slurm/phoenix/slurm.conf PATH=/vol/slurm/phoenix/bindir/bin:$PATH
mkdir -p logs results
stage=$1
case "$stage" in
    geometry) args=(-c 4 --mem=12G --array=0-2) ;;
    evaluate) args=(-c 1 --mem=5G --array="${ARRAY:-0-28%16}" --dependency="afterok:$(cat logs/geometry.id)") ;;
    *) exit 1 ;;
esac
tag="$stage${SUFFIX:-}"
if [[ ! -s logs/$tag.id ]]; then
    sbatch --parsable -p short -t 00:50:00 -J "head-$stage" \
        --exclude='arion-02,wadi-05,gringolet-05,creek-[01-02],dumfries-[004-010],binky-[01-05],gringolet-[02-03],incitatus-02,wadi-04' \
        "${args[@]}" -o "$PWD/logs/$stage-%A_%a.log" worker.sh "$stage" > "logs/$tag.id"
fi
cat "logs/$tag.id"
