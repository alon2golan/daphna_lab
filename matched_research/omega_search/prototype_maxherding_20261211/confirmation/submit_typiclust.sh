#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
export SLURM_CONF=/vol/slurm/phoenix/slurm.conf PATH=/vol/slurm/phoenix/bindir/bin:$PATH
record=fresh-typiclust.id
if [[ ! -s $record ]]; then
 sbatch --parsable -p short -J max-typiclust -c 3 --mem=16G --gres=gg:g0:1,vmem:8g -t 02:30:00 --array=0-23%5 --nice=130 --exclude='creek-[01-02],dumfries-[004-010],binky-[01-05],gringolet-[02-03],wadi-04,incitatus-02' -o "$PWD/typiclust-%A_%a.log" --wrap='bash job.sh typiclust "$SLURM_ARRAY_TASK_ID"' > "$record"
fi
cat "$record"
