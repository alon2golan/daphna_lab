#!/bin/bash
set -euo pipefail
cd "$(dirname "$0")"
check=$(sbatch --parsable -p short --exclude=creek-01 --mem=6G -c 2 --time=00:40:00 -J npc-replay-check -o 'verify-%j.log' --wrap='bash job.sh prepare')
batch=$(sbatch --parsable -p short --exclude='creek-01,dumfries-[004-010]' --dependency="afterok:$check" --kill-on-invalid-dep=yes --array=0-19%6 --mem=24G -c 2 --gres=gg:g0:1,vmem:8g --time=04:00:00 -J npc-replay-head -o 'fit-%A_%a.log' --wrap='bash job.sh fit "$SLURM_ARRAY_TASK_ID"')
output=$(sbatch --parsable -p short --exclude=creek-01 --dependency="afterok:$batch" --kill-on-invalid-dep=yes --mem=4G -c 1 --time=00:20:00 -J npc-head-export -o 'export-%j.log' --wrap='bash job.sh collect')
echo "Validation $check; 20 trajectories $batch; verified export $output"
