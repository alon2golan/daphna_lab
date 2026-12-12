#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
export SLURM_CONF=/vol/slurm/phoenix/slurm.conf PATH=/vol/slurm/phoenix/bindir/bin:$PATH
exec 9>logs/ties.lock
flock -x 9
if [[ ! -s logs/ties.id ]]; then
    sbatch --parsable -p short -c 2 --mem=10G -t 00:25:00 -J hh-raw-ties -o "$PWD/logs/raw-ties-%j.log" --wrap='bash job.sh raw_ties.py' >logs/ties.id
fi
cat logs/ties.id
