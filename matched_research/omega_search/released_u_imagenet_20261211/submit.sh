#!/bin/bash
set -euo pipefail
cd "$(dirname "$0")"
export SLURM_CONF=/vol/slurm/phoenix/slurm.conf PATH=/vol/slurm/phoenix/bindir/bin:$PATH
opts=(--parsable -p short --kill-on-invalid-dep=yes --exclude='creek-[01-02],dumfries-[004-010],binky-[01-05],gringolet-02,incitatus-02')
query=$(sbatch "${opts[@]}" -c 4 --mem=48G --gres=gpu:a5000:1 -t 05:00:00 -J i50-u-release -o acquisition-%j.log --wrap='bash job.sh acquire')
readout=$(sbatch "${opts[@]}" --dependency="afterok:$query" -c 4 --mem=10G -t 01:00:00 -J i50-u-pair -o readout-%j.log --wrap='bash job.sh score')
echo "acquire=$query readout=$readout"
