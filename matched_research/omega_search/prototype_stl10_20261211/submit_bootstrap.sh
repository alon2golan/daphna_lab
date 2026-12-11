#!/bin/bash
set -euo pipefail
cd "$(dirname "$0")"
export SLURM_CONF=/vol/slurm/phoenix/slurm.conf PATH=/vol/slurm/phoenix/bindir/bin:$PATH
exec 9>bootstrap.lock
flock -x 9
[[ -s bootstrap.id ]] || sbatch --parsable -p short --exclude='creek-[01-02],dumfries-[004-010],binky-[01-05],gringolet-[02-03],incitatus-02,wadi-04' -c 4 --mem=6G -t 01:00:00 -J stl-image-ci -o bootstrap-%j.log --wrap='bash job.sh bootstrap' > bootstrap.id
cat bootstrap.id
