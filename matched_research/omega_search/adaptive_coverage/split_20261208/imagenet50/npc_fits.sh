#!/bin/bash
set -euo pipefail
cd "$(dirname "$0")"
export PATH=/vol/slurm/phoenix/bindir/bin:$PATH SLURM_CONF=/vol/slurm/phoenix/slurm.conf
# The selector array has 2 arms/condition; the shared evaluator has 25.
sbatch --parsable -p short --kill-on-invalid-dep=yes --dependency="aftercorr:$1" --array=0-17%4 --gres=gg:g0:1,vmem:8g --exclude='gringolet-02,creek-01,dumfries-[004-010],binky-[01-05]' -c 3 --mem=18G -t 12:00:00 -o grid-npc-fit-%A_%a.log --wrap='bash grid_job.sh fit "$((SLURM_ARRAY_TASK_ID/2*25+6+SLURM_ARRAY_TASK_ID%2))"'
