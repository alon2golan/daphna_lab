#!/bin/bash
set -euo pipefail
p=/cs/labs/daphna/tomn/projects
w=$p/cifar100_released_weight_only_20261203
logs=$p/cifar100_radius_confirmation_20261203
common=(--parsable -p short --chdir="$logs" --exclude='creek-01,dumfries-[004-010],binky-[01-05]' --kill-on-invalid-dep=yes --nice=350)
large=(--gres=gpu:a5000:1 --mem=48G -c 3)
prep=$(sbatch "${common[@]}" --mem=12G -c 1 -t 00:30:00 -J u-weight-prep -o "$logs/uw-prep-%j.log" "$w/job.sh" prepare)
parity=$(sbatch "${common[@]}" "${large[@]}" --dependency="afterok:$prep" -t 02:00:00 -J u-weight-pass -o "$logs/uw-pass-%j.log" "$w/job.sh" parity)
anchors=$(sbatch "${common[@]}" "${large[@]}" --dependency="afterok:$parity" --array=0-2%2 -t 08:00:00 -J u-weight-sel -o "$logs/uw-sel-%A_%a.log" --wrap="bash '$w/job.sh' anchors \"\$SLURM_ARRAY_TASK_ID\"")
check=$(sbatch "${common[@]}" --dependency="afterok:$anchors" --mem=12G -c 1 -t 00:30:00 -J u-weight-equal -o "$logs/uw-equal-%j.log" "$w/job.sh" check)
cert=$(sbatch "${common[@]}" --dependency="afterok:$check" --array=2-10,12-19%2 --gres=gpu:a5000:1 --mem=20G -c 3 -t 04:00:00 -J u-weight-cert -o "$logs/uw-cert-%A_%a.log" --wrap="bash '$w/job.sh' certify \"\$SLURM_ARRAY_TASK_ID\"")
fit=$(sbatch "${common[@]}" --dependency="afterok:$cert" --array=0-19%3 --gres=gg:g0:1,vmem:8g --mem=20G -c 3 -t 04:00:00 -J u-weight-fit -o "$logs/uw-fit-%A_%a.log" --wrap="bash '$w/job.sh' evaluate \"\$SLURM_ARRAY_TASK_ID\"")
out=$(sbatch "${common[@]}" --dependency="afterok:$fit" --mem=12G -c 1 -t 00:30:00 -J u-weight-out -o "$logs/uw-out-%j.log" "$w/job.sh" collect)
printf 'prepare=%s parity=%s anchors=%s check=%s cert=%s fit=%s export=%s\n' "$prep" "$parity" "$anchors" "$check" "$cert" "$fit" "$out"
