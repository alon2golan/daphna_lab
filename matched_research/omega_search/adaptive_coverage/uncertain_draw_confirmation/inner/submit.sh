#!/bin/bash
set -euo pipefail
p=/cs/labs/daphna/tomn/projects
w=$p/cifar100_inner_support_draws_20261203
logs=$p/cifar100_radius_confirmation_20261203
common=(--parsable -p short --chdir="$logs" --exclude='creek-01,dumfries-[004-010],binky-[01-05]' --kill-on-invalid-dep=yes)
prep=$(sbatch "${common[@]}" --mem=12G -c 2 -t 00:30:00 -J inner-fresh-prep -o "$logs/inner-prep-%j.log" "$w/job.sh" prepare)
orders=$(sbatch "${common[@]}" --dependency="afterok:$prep" --array=0-19%5 --mem=24G -c 3 -t 02:00:00 -J inner-fresh-sel -o "$logs/inner-orders-%A_%a.log" --wrap="bash '$w/job.sh' acquire \"\$SLURM_ARRAY_TASK_ID\"")
ready=(--dependency="afterok:$orders")
knn=$(sbatch "${common[@]}" "${ready[@]}" --array=0-21%5 --mem=10G -c 3 -t 01:00:00 -J inner-fresh-nn -o "$logs/inner-knn-%A_%a.log" --wrap="bash '$w/job.sh' replay \"\$SLURM_ARRAY_TASK_ID\"")
fit=$(sbatch "${common[@]}" "${ready[@]}" --array=0-21%2 --nice=450 --gres=gg:g0:1,vmem:8g --mem=20G -c 2 -t 02:30:00 -J inner-fresh-mlp -o "$logs/inner-model-%A_%a.log" --wrap="bash '$w/job.sh' fit \"\$SLURM_ARRAY_TASK_ID\"")
nn_export=$(sbatch "${common[@]}" --dependency="afterok:$knn" --mem=8G -c 1 -t 00:30:00 -J inner-nn-export -o "$logs/inner-nn-export-%j.log" "$w/job.sh" collect-nn)
final=$(sbatch "${common[@]}" --dependency="afterok:$nn_export:$fit" --mem=12G -c 2 -t 00:30:00 -J inner-all-export -o "$logs/inner-all-export-%j.log" "$w/job.sh" collect)
printf 'prepare=%s orders=%s nn=%s fit=%s nn_export=%s final=%s\n' "$prep" "$orders" "$knn" "$fit" "$nn_export" "$final"
