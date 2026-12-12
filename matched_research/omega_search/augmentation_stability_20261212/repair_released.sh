#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")";work=$PWD
export SLURM_CONF=/vol/slurm/phoenix/slurm.conf PATH=/vol/slurm/phoenix/bindir/bin:$PATH
exec 9>submission.lock;flock -x 9
old=$(cat cifar/jobs/released.id);old_fits=$(cat cifar/jobs/published.id);typi=$(cat cifar/jobs/typi.id)
common=(--parsable --chdir=/cs/labs/daphna/tomn/projects -p short -c 3 -t 08:00:00 --kill-on-invalid-dep=yes)
if [[ ! -s cifar/jobs/released_a10.id ]]; then
    sbatch "${common[@]}" --mem=28G --gres=gpu:a10:1 --array=0-9%2 --dependency="afterany:$old" --job-name=view-rel-a10 \
         --output="$work/log-cifar-rel-a10-%A_%a.txt" --wrap="bash $work/job.sh controls released cifar \$SLURM_ARRAY_TASK_ID" > cifar/jobs/released_a10.id
fi
rel=$(cat cifar/jobs/released_a10.id)
if [[ ! -s cifar/jobs/published_a10.id ]]; then
    sbatch "${common[@]}" --mem=17G --gres=gg:g0:1,vmem:6g --array=0-9%3 --dependency="aftercorr:$rel,afterok:$typi,afterany:$old_fits" --job-name=view-rel-fit \
         --output="$work/log-cifar-rel-fit-%A_%a.txt" --wrap="bash $work/job.sh native cifar \$SLURM_ARRAY_TASK_ID published all" > cifar/jobs/published_a10.id
fi
cat cifar/jobs/released_a10.id cifar/jobs/published_a10.id
