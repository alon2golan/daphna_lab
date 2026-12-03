#!/bin/bash
set -euo pipefail
cd "$(dirname "$0")"
bash job.sh preflight
common=(--parsable -p short --exclude='creek-01,dumfries-[004-010]' -c 3)
cpu=$(sbatch "${common[@]}" --array=0-19%6 --mem=22G --time=02:00:00 -J support-pool -o 'pool-%A_%a.log' --wrap='bash job.sh candidate "$SLURM_ARRAY_TASK_ID"')
controls=${1:-}
if [[ -z "$controls" ]]; then
    controls=$(sbatch "${common[@]}" --array=0-19%4 --gres=gg:g0:1,vmem:8g --mem=24G --time=03:30:00 -J u-pool -o 'u-%A_%a.log' --wrap='bash job.sh uherding "$SLURM_ARRAY_TASK_ID"')
fi
ce=$(sbatch "${common[@]}" --dependency="afterok:$cpu" --kill-on-invalid-dep=yes --mem=3G --time=00:20:00 -J support-pool-out -o 'poolout-%j.log' --wrap='bash job.sh candidate')
ue=$(sbatch "${common[@]}" --dependency="afterok:$controls:$ce" --kill-on-invalid-dep=yes --mem=3G --time=00:20:00 -J u-pool-out -o 'uout-%j.log' --wrap='bash job.sh uherding')
echo "candidate=$cpu reference=$controls candidate_export=$ce complete_export=$ue"
