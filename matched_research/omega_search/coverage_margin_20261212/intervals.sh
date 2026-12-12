#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
export SLURM_CONF=/vol/slurm/phoenix/slurm.conf PATH=/vol/slurm/phoenix/bindir/bin:$PATH
exec 9>logs/lock; flock -x 9
for b in imagenet50 byol simclr; do
    if [[ "$b" == simclr && $(wc -l < simclr/native/cifar100n_joint_pc.csv) -lt 15 ]]; then echo "Waiting for SimCLR";continue;fi
    if [[ ! -s "$b/interval.id" ]]; then
        sbatch --parsable -p short --nice=1700 --chdir=/tmp -c 2 --mem=12G -t 00:20:00 \
            -J "paired-images" -o "$PWD/logs/interval-%j.log" \
            --wrap="bash '$PWD/interval_job.sh' $b" > "$b/interval.id.pending"
        mv "$b/interval.id.pending" "$b/interval.id"
    fi
    echo "$b $(cat "$b/interval.id")"
done
