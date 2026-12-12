#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
export SLURM_CONF=/vol/slurm/phoenix/slurm.conf PATH=/vol/slurm/phoenix/bindir/bin:$PATH
exec 9>intervals.lock
flock -x 9
for b in simclr byol imagenet50; do
    for arm in shared_pc independent_pc; do test "$(wc -l < "$b/native/clean_$arm.csv")" -eq 15; done
    if [[ ! -s "$b/intervals.id" ]]; then
        sbatch --parsable -p short --nice=100 -c 2 --mem=8G -t 00:20:00 -J shared-ci --chdir=/tmp \
            -o "$PWD/$b/intervals-%j.log" --wrap="bash '$PWD/job.sh' intervals $b" > "$b/intervals.id"
    fi
    echo "$b $(cat "$b/intervals.id")"
done
