#!/bin/bash
set -euo pipefail
cd "$(dirname "$0")"
export SLURM_CONF=/vol/slurm/phoenix/slurm.conf PATH=/vol/slurm/phoenix/bindir/bin:$PATH
exec 9>replay.lock
flock -x 9
[[ -s replay.id ]] || sbatch --parsable -p short --dependency="afterok:$(cat raw.id)" --kill-on-invalid-dep=yes --exclude='creek-[01-02],dumfries-[004-010],binky-[01-05],gringolet-[02-03],incitatus-02,wadi-04' -c 2 --mem=8G --gres=gg:g0:1,vmem:8g -t 00:40:00 -J stl-replay -o replay-%j.log --wrap="bash job.sh replay" > replay.id
cat replay.id
