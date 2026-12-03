#!/bin/bash
set -euo pipefail
p=/cs/labs/daphna/tomn/projects
w=$(cd "$(dirname "$0")" && pwd)
logs=$p/cifar100_radius_confirmation_20261203
export UH_WEIGHT_RUNNER="$w"
# Preserve the reviewed classification environment and substitute only the
# decision entry point. Its JSON file lists the exact native gate outcomes.
jobs=$(sed 's@/study.py@/extend.py@' "$w/job.sh" | bash)
if [[ -z "$jobs" ]]; then
  echo "No frozen native scope qualified for extension"
  exit 0
fi
common=(--parsable --export="ALL,UH_WEIGHT_RUNNER=$w" -p short --chdir="$logs" --exclude='creek-01,dumfries-[004-010],binky-[01-05]' --kill-on-invalid-dep=yes --nice=350)
fit=$(sbatch "${common[@]}" --array="${jobs}%3" --gres=gg:g0:1,vmem:8g --mem=20G -c 3 -t 04:00:00 -J u-weight-all-budgets -o "$logs/uw-extended-%A_%a.log" --wrap="bash '$w/job.sh' extended \"\$SLURM_ARRAY_TASK_ID\"")
out=$(sbatch "${common[@]}" --dependency="afterok:$fit" --mem=12G -c 1 -t 00:30:00 -J u-weight-extended-out -o "$logs/uw-extended-out-%j.log" "$w/job.sh" collect)
printf 'task_indices=%s extended_fit=%s final_export=%s\n' "$jobs" "$fit" "$out"
