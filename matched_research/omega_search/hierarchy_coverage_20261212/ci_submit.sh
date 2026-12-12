#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
export SLURM_CONF=/vol/slurm/phoenix/slurm.conf PATH=/vol/slurm/phoenix/bindir/bin:$PATH
exec 9>logs/ci_submit.lock
flock -x 9
for bank in simclr imagenet50; do
    for parent in probcover maxherding; do
        tag="$bank-$parent"
        fits=$(cat "logs/fits-$tag.id")
        if [[ ! -s "logs/ci-$tag.id" ]]; then
            sbatch --parsable -p short -c 2 --mem=16G -t 00:35:00 --kill-on-invalid-dep=yes -J "hh-ci-$tag" \
            --dependency="afterok:${fits}_0:${fits}_1" -o "$PWD/logs/ci-$tag-%j.log" \
            --wrap="bash job.sh clean_ci.py $bank $parent" >"logs/ci-$tag.id"
        fi
        echo "$tag,$(cat "logs/ci-$tag.id")"
    done
done
