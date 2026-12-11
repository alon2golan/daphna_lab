#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
export SLURM_CONF=/vol/slurm/phoenix/slurm.conf PATH=/vol/slurm/phoenix/bindir/bin:$PATH
record=image-npc-alts.id
if [[ ! -s $record ]]; then
 sbatch --parsable -p short -J max-npc-alts -c 4 --mem=13G -t 00:40:00 --array=0-1%2 --nice=150 --exclude='creek-[01-02],dumfries-[004-010],binky-[01-05],gringolet-[02-03],wadi-04,incitatus-02' -o "$PWD/image-npc-alts-%A_%a.log" --wrap='case "$SLURM_ARRAY_TASK_ID" in 0) d=2026121201;; 1) d=2026121202;; esac; STUDY_DRIVER=image_npc_alts.py bash job.sh "$d"' > "$record"
fi
cat "$record"
