#!/bin/bash
set -euo pipefail
p=/cs/labs/daphna/tomn/projects
w=$p/cifar100_sqrt_vote_40k_20261203
logs=$p/cifar100_radius_confirmation_20261203
common=(--parsable -p short --chdir="$logs" --exclude='creek-01,dumfries-[004-010],binky-[01-05]' --nice=450 --kill-on-invalid-dep=yes)
p0=$(sbatch "${common[@]}" --mem=12G -c 2 -t 00:40:00 -J vote40-prep -o "$logs/vote40-pre-%j.log" "$w/job.sh" prepare)
nn=$(sbatch "${common[@]}" --dependency="afterok:$p0" --mem=12G -c 3 -t 01:00:00 -J vote40-nn -o "$logs/vote40-nn-%j.log" "$w/job.sh" secondary)
audit=$(sbatch "${common[@]}" --dependency="afterok:$nn" --mem=12G -c 2 -t 01:00:00 -J vote40-cache -o "$logs/vote40-cache-%j.log" "$w/job.sh" audit)
fit=$(sbatch "${common[@]}" --dependency="afterok:$audit" --array=0-17%2 --gres=gg:g0:1,vmem:8g --mem=20G -c 2 -t 02:00:00 -J vote40-fit -o "$logs/vote40-fit-%A_%a.log" --wrap="bash '$w/job.sh' fit \"\$SLURM_ARRAY_TASK_ID\"")
out=$(sbatch "${common[@]}" --dependency="afterok:$fit" --mem=12G -c 1 -t 00:30:00 -J vote40-out -o "$logs/vote40-export-%j.log" "$w/job.sh" collect)
printf 'prepare=%s secondary=%s cache=%s native=%s export=%s\n' "$p0" "$nn" "$audit" "$fit" "$out"
