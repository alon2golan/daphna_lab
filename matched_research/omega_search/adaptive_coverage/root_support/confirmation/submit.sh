#!/bin/bash
set -euo pipefail
p=/cs/labs/daphna/tomn/projects
w=$p/cifar100_sqrt_vote_fresh_20261203
logs=$p/cifar100_radius_confirmation_20261203
common=(--parsable -p short --chdir="$logs" --exclude='creek-01,dumfries-[004-010],binky-[01-05]' --nice=450 --kill-on-invalid-dep=yes)
prepare=$(sbatch "${common[@]}" --mem=12G -c 2 -t 00:30:00 -J vote-fi-prep -o "$logs/vote-fi-prep-%j.log" "$w/job.sh" prepare)
order=$(sbatch "${common[@]}" --dependency="afterok:$prepare" --array=0-15%4 --mem=24G -c 3 -t 02:00:00 -J vote-fi-order -o "$logs/vote-fi-order-%A_%a.log" --wrap="bash '$w/job.sh' acquire \"\$SLURM_ARRAY_TASK_ID\"")
nn=$(sbatch "${common[@]}" --dependency="afterok:$order" --array=0-15%4 --mem=10G -c 3 -t 01:00:00 -J vote-fi-nn -o "$logs/vote-fi-nn-%A_%a.log" --wrap="bash '$w/job.sh' replay \"\$SLURM_ARRAY_TASK_ID\"")
fit=$(sbatch "${common[@]}" --dependency="afterok:$order" --array=0-15%2 --gres=gg:g0:1,vmem:8g --mem=20G -c 2 -t 02:00:00 -J vote-fi-mlp -o "$logs/vote-fi-mlp-%A_%a.log" --wrap="bash '$w/job.sh' fit \"\$SLURM_ARRAY_TASK_ID\"")
exportnn=$(sbatch "${common[@]}" --dependency="afterok:$nn" --mem=12G -c 1 -t 00:30:00 -J vote-fi-nout -o "$logs/vote-fi-nout-%j.log" "$w/job.sh" collect-nn)
exportall=$(sbatch "${common[@]}" --dependency="afterok:$fit:$exportnn" --mem=12G -c 1 -t 00:30:00 -J vote-fi-out -o "$logs/vote-fi-out-%j.log" "$w/job.sh" collect)
printf 'prepare=%s orders=%s nn=%s fit=%s secondary=%s final=%s\n' "$prepare" "$order" "$nn" "$fit" "$exportnn" "$exportall"
