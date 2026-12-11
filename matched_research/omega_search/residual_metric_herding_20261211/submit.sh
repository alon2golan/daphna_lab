#!/usr/bin/env bash
set -eu -o pipefail
cd "$(dirname "$0")"
export SLURM_CONF=/vol/slurm/phoenix/slurm.conf PATH=/vol/slurm/phoenix/bindir/bin:$PATH
exec 9>submission.lock
flock -x 9
for bank in byol simclr imagenet50; do
    mkdir -p "$bank"
    if [[ ! -s "$bank/run.id" ]]; then
        sbatch --parsable -p short -J metric-herd -c 5 --mem=48G -t 04:00:00 --exclude='creek-[01-02],dumfries-[004-010],binky-[01-05],gringolet-[02-03],incitatus-02' -o "$bank/run-%j.log" --wrap="bash job.sh $bank select && bash job.sh $bank nearest" > "$bank/run.id"
    fi
    echo "$bank,$(cat "$bank/run.id")"
done
