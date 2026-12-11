#!/bin/bash
set -euo pipefail
cd "$(dirname "$0")"
export SLURM_CONF=/vol/slurm/phoenix/slurm.conf PATH=/vol/slurm/phoenix/bindir/bin:$PATH
export IMAGENET_SELECTOR=${1:-local_ball}
case "$IMAGENET_SELECTOR" in
    local_ball) tag=lb50 ;;
    density_vote) tag=dv50 ;;
    radius_outer_bootstrap_exp) tag=cv50e ;;
    radius_outer_bootstrap_log) tag=cv50l ;;
    *) echo "Unknown selector $IMAGENET_SELECTOR" >&2; exit 2 ;;
esac
if [[ $(basename "$PWD") != "imagenet50_${IMAGENET_SELECTOR}_20261211" ]]; then
    echo "Submit from the matching selector directory" >&2
    exit 2
fi
opts=(--parsable -p short --kill-on-invalid-dep=yes --exclude='creek-[01-02],dumfries-[004-010],binky-[01-05],gringolet-02,incitatus-02')
selection_flags=()
selection_command='bash job.sh select'
dependency=afterok
if [[ "$IMAGENET_SELECTOR" == radius_outer_bootstrap_* ]]; then
    check=$(sbatch "${opts[@]}" -J "$tag"-check -c 3 --mem=18G -t 01:00:00 -o check-%j.log --wrap='bash job.sh check')
    echo "replay=$check"
    selection_flags+=(--array=0-8%3 --dependency="afterok:$check")
    selection_command='bash job.sh select "$SLURM_ARRAY_TASK_ID"'
    dependency=aftercorr
fi
select=$(sbatch "${opts[@]}" "${selection_flags[@]}" -J "$tag"-sel --mem=48G -c 4 -t 08:00:00 -o select-%A_%a.log --wrap="$selection_command")
fit=$(sbatch "${opts[@]}" -J "$tag"-fit --dependency="$dependency:$select" --array=0-8%4 --gres=gg:g0:1,vmem:8g --mem=18G -c 3 -t 10:00:00 -o fit-%A_%a.log --wrap='bash job.sh fit "$SLURM_ARRAY_TASK_ID"')
collect=$(sbatch "${opts[@]}" -J "$tag"-out --dependency="afterok:$fit" --mem=6G -c 1 -t 00:30:00 -o export-%j.log --wrap='bash job.sh collect')
echo "select=$select fit=$fit export=$collect"
