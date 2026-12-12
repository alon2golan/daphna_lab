#!/usr/bin/env bash
# ImageNet50 clean passed its prespecified screening threshold. Fit the saved
# three histories at the ten remaining budgets without selecting again.
set -euo pipefail
cd "$(dirname "$0")"
export SLURM_CONF=/vol/slurm/phoenix/slurm.conf PATH=/vol/slurm/phoenix/bindir/bin:$PATH
exec 9>logs/lock; flock -x 9
for method in uherding_replay chance_margin pair_margin; do
    test -s "imagenet50/evaluation/orders/clean/$method.npz"
    test "$(wc -l <"imagenet50/native/clean_$method.csv")" -ge 5
done
if [[ ! -s imagenet50/full.id ]]; then
    sbatch --parsable -p short --nice=875 --chdir=/tmp --gres=gpu:a10:1 -c 3 --mem=22G -t 01:45:00 \
        -J margin-clean-full -o "$PWD/logs/clean-imagenet50-%j.log" \
        --wrap="bash '$PWD/job.sh' imagenet50 0 full" > imagenet50/full.id
fi
cat imagenet50/full.id
