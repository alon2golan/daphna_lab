#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
export SLURM_CONF=/vol/slurm/phoenix/slurm.conf PATH=/vol/slurm/phoenix/bindir/bin:$PATH
exec 9>submit.lock
flock -x 9
test ! -s pairs.id
mkdir -p logs scores
bash pair.sh verify
sbatch --parsable -p short --nice=150 --exclude='creek-[01-04],dumfries-[004-010],binky-[01-05],gringolet-02,incitatus-02' -c 3 --mem=28G --gres=gg:g0:1,vmem:12g -t 09:00:00 --array=0-61%3 -J cov-locked-u -o "$PWD/logs/pair-%A_%a.log" --chdir=/tmp --wrap="bash '$PWD/pair.sh' \$SLURM_ARRAY_TASK_ID" |tee pairs.id
