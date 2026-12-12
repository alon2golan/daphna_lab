#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
export SLURM_CONF=/vol/slurm/phoenix/slurm.conf PATH=/vol/slurm/phoenix/bindir/bin:$PATH
exec 9>logs/lock; flock -x 9
orig=$(cat release.id)
test "$(sacct -X -j "$orig" -n -P --format=State | head -1)" = FAILED
if [[ ! -s release_repair.id ]]; then
    sbatch --parsable -p short --nice=1450 --chdir=/tmp --gres=gpu:a10:1 -c 3 --mem=25G -t 01:55:00 \
        -J "actual-margin" -o "$PWD/logs/release-%j.log" \
        --wrap="bash '$PWD/release.sh' screen" > release_repair.id.pending
    mv release_repair.id.pending release_repair.id
fi
cat release_repair.id
