#!/bin/bash
set -euo pipefail
p=/cs/labs/daphna/tomn/projects
w=$(cd "$(dirname "$0")" && pwd)
logs=$p/cifar100_radius_confirmation_20261203
common=(--parsable --export="ALL,UH_WEIGHT_RUNNER=$w" -p short --chdir="$logs" --exclude='creek-01,dumfries-[004-010],binky-[01-05]' --kill-on-invalid-dep=yes --nice=350)
cert=$(sbatch "${common[@]}" --array=2-10,12-19%2 --gres=gpu:a5000:1 --mem=20G -c 3 -t 02:00:00 -J u-weight-cert -o "$logs/uw-cert-%A_%a.log" --wrap="bash '$w/job.sh' certify \"\$SLURM_ARRAY_TASK_ID\"")
fit=$(sbatch "${common[@]}" --dependency="aftercorr:$cert" --array=2-10,12-19%3 --gres=gg:g0:1,vmem:8g --mem=20G -c 3 -t 02:00:00 -J u-weight-model -o "$logs/uw-model-%A_%a.log" --wrap="bash '$w/job.sh' evaluate \"\$SLURM_ARRAY_TASK_ID\"")
out=$(sbatch "${common[@]}" --dependency="afterok:$fit" --mem=12G -c 1 -t 00:30:00 -J u-weight-reout -o "$logs/uw-reout-%j.log" "$w/job.sh" collect)
printf 'cert=%s fit=%s out=%s\n' "$cert" "$fit" "$out"
