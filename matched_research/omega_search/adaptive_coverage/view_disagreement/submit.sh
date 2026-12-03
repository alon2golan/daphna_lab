#!/bin/bash
set -euo pipefail
p=/cs/labs/daphna/tomn/projects
w=$p/cifar100_view_disagreement_20261203
# This path already mounts before Slurm initializes stdout on the study nodes.
logdir=$p/cifar100_radius_confirmation_20261203
common=(--parsable -p short --chdir="$logdir" --exclude='creek-01,dumfries-[004-010],binky-[01-05]' --kill-on-invalid-dep=yes)
prepare=$(sbatch "${common[@]}" --job-name=view-prep --mem=12G -c 2 --time=00:45:00 -o "$logdir/view-prep-%j.log" "$w/job.sh" prepare)
select=$(sbatch "${common[@]}" --dependency="afterok:$prepare" --job-name=view-select --array=0-19%4 --mem=36G -c 3 --time=03:00:00 -o "$logdir/view-purchase-%A_%a.log" --wrap="bash '$w/job.sh' select \"\$SLURM_ARRAY_TASK_ID\"")
knn=$(sbatch "${common[@]}" --dependency="afterok:$select" --job-name=view-1nn --array=0-19%4 --mem=10G -c 3 --time=00:45:00 -o "$logdir/view-knn-%A_%a.log" --wrap="bash '$w/job.sh' nn \"\$SLURM_ARRAY_TASK_ID\"")
fit=$(sbatch "${common[@]}" --dependency="aftercorr:$select" --job-name=view-mlp --nice=90 --array=0-19%3 --mem=24G -c 2 --gres=gg:g0:1,vmem:8g --time=03:00:00 -o "$logdir/view-fit-%A_%a.log" --wrap="bash '$w/job.sh' fit \"\$SLURM_ARRAY_TASK_ID\"")
nn_export=$(sbatch "${common[@]}" --dependency="afterok:$knn" --job-name=view-nn-export --mem=8G -c 1 --time=00:20:00 -o "$logdir/view-nn-export-%j.log" "$w/job.sh" export-nn)
final=$(sbatch "${common[@]}" --dependency="afterok:$nn_export:$fit" --job-name=view-all-export --mem=16G -c 2 --time=00:30:00 -o "$logdir/view-export-%j.log" "$w/job.sh" collect)
printf 'prepare=%s select=%s 1nn=%s native=%s nn_export=%s final=%s\n' "$prepare" "$select" "$knn" "$fit" "$nn_export" "$final"
