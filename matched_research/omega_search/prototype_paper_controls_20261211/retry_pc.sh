#!/bin/bash
set -euo pipefail
cd "$(dirname "$0")"
export SLURM_CONF=/vol/slurm/phoenix/slurm.conf PATH=/vol/slurm/phoenix/bindir/bin:$PATH
python3 recover_cache.py
cases='set -- clean sym20 sym30; shift "$SLURM_ARRAY_TASK_ID";'
for b in byol simclr; do
 sbatch --parsable -p short --exclude='creek-[01-04],dumfries-[004-010],binky-[01-05],gringolet-02,incitatus-02' -c 3 -t 10:00:00 --gres=gg:g0:1,vmem:12g --mem=28G --array=0-2%3 -J "$b-pc-final" -o "$b-pc-final-%A_%a.log" --wrap="$cases bash job.sh fit $b \$1 pc_calibrated"
done
