#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
export SLURM_CONF=/vol/slurm/phoenix/slurm.conf PATH=/vol/slurm/phoenix/bindir/bin:$PATH
for case in clean sym20 sym30 sym40 sym50 asym20 asym30 asym40 asym50; do
  for method in random500_control published_daem_margin; do
    test -s "imagenet50/evaluation/orders/$case/$method.npz"
    test -s "imagenet50/nearest/${case}_${method}.csv"
  done
done
if [[ ! -s imagenet50/native.measured.id ]]; then
  sbatch --parsable -p short -c 4 --mem=16G --gres=gpu:a10:1 -t 08:00:00 --chdir=/tmp --array=1,2,3,5%3 \
    -J daem-fit-image -o "$PWD/imagenet50/fit-%A_%a.log" \
    --wrap="bash '$PWD/phoenix_checked.sh' fit imagenet50 \$SLURM_ARRAY_TASK_ID" > imagenet50/native.measured.id
fi
if [[ ! -s imagenet50/cpu_check.measured.id ]]; then
  sbatch --parsable -p short -c 2 --mem=8G -t 02:00:00 --chdir=/tmp --array=0,1,4%2 \
    -J daem-cpu-image -o "$PWD/imagenet50/cpu-%A_%a.log" \
    --wrap="case \$SLURM_ARRAY_TASK_ID in 0) c=clean;; 1) c=sym20;; 4) c=sym50;; esac; bash '$PWD/phoenix_checked.sh' cpu-check imagenet50 \$c" > imagenet50/cpu_check.measured.id
fi
cat imagenet50/native.measured.id imagenet50/cpu_check.measured.id
