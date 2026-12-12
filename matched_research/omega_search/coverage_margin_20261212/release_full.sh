#!/usr/bin/env bash
# Score all additional checkpoints on both existing, identity-checked trajectories.
set -euo pipefail
cd "$(dirname "$0")"
export SLURM_CONF=/vol/slurm/phoenix/slurm.conf PATH=/vol/slurm/phoenix/bindir/bin:$PATH
exec 9>logs/lock; flock -x 9
if [[ ! -s release_full.id ]]; then
    test "$(sacct -X -j "$(cat release_repair.id)" -n -P --format=State | head -1)" = COMPLETED
    for method in paired_margin released_chance; do
        test -s "imagenet50/certificates/clean_$method.json"
        test "$(wc -l <"imagenet50/native/clean_$method.csv")" -eq 5
    done
    sbatch --parsable -p short --nice=1910 --chdir=/tmp --gres=gpu:a10:1 -c 3 --mem=25G -t 01:30:00 \
        -J "release-curves" -o "$PWD/logs/release-curves-%j.log" \
        --wrap="bash '$PWD/release.sh' full" > release_full.id.pending
    mv release_full.id.pending release_full.id
fi
cat release_full.id
