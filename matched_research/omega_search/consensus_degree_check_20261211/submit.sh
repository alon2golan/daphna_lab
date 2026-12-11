#!/bin/bash
set -euo pipefail
cd "$(dirname "$0")"
export SLURM_CONF=/vol/slurm/phoenix/slurm.conf PATH=/vol/slurm/phoenix/bindir/bin:$PATH
opts=(--parsable -p short --kill-on-invalid-dep=yes --exclude='creek-[01-02],dumfries-[004-010],binky-[01-05],gringolet-02,incitatus-02')
exec 9>submission.lock
flock -x 9
for bank in byol simclr imagenet50; do
    mkdir -p "$bank"
    if ! test -s "$bank/degree.id"; then sbatch "${opts[@]}" -J pc-degree -c 4 --mem=32G -t 04:00:00 -o "$bank/degree-%j.log" --wrap="bash job.sh $bank select && bash job.sh $bank nearest" > "$bank/degree.id"; fi
    echo "$bank $(cat "$bank/degree.id")"
done
