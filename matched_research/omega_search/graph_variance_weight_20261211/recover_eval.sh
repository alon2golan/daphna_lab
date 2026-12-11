#!/usr/bin/env bash
# Schedule new indices only for terminal failed/cancelled pieces; preserve all prior checkpoints.
set -euo pipefail
cd "$(dirname "$0")"
export SLURM_CONF=/vol/slurm/phoenix/slurm.conf PATH=/vol/slurm/phoenix/bindir/bin:$PATH
exec 8>eval_jobs/recover.lock
flock -x 8
for tag in screen-byol screen-simclr screen-imagenet50 backfill; do
    base=$(cat "eval_jobs/$tag.id")
    failed=$(sacct -X -n -P -j "$base" --format=JobID,State | awk -F '|' '$1 ~ /_[0-9]+$/ && $2 ~ /(FAILED|CANCELLED|TIMEOUT|OUT_OF_MEMORY|NODE_FAIL)/ {n=split($1,a,"_"); print a[n]}' | sort -un | paste -sd, -)
    [[ -n "$failed" ]] || continue
    rec="eval_jobs/recover-$tag.id"
    if [[ -s $rec ]]; then continue; fi
    if [[ $tag == backfill ]]; then
        cmd='bash eval_job.sh backfill all $SLURM_ARRAY_TASK_ID'
        dep="afterok:$(cat byol/order.id):$(cat simclr/order.id):$(cat imagenet50/order.id):$(cat eval_jobs/ref-byol.id):$(cat eval_jobs/ref-simclr.id):$(cat eval_jobs/ref-imagenet50.id)"
    else
        b=${tag#screen-}
        cmd="bash eval_job.sh screen $b \$SLURM_ARRAY_TASK_ID"
        dep="afterok:$(cat "$b/order.id"):$(cat "eval_jobs/nn-$b.id"):$(cat "eval_jobs/ref-$b.id")"
    fi
    sbatch --parsable -p short --dependency="$dep" --kill-on-invalid-dep=yes --nice=125 --gres=gg:g0:1,vmem:8g -c 3 --mem=16G -t 03:00:00 --array="${failed}%2" --exclude='creek-[01-03],dumfries-[004-010],binky-[01-05],gringolet-[02-03],wadi-04,incitatus-02' -J gv-retry -o "$PWD/eval_jobs/recover-$tag-%A_%a.log" --wrap="$cmd" > "$rec"
    echo "$tag,$(cat "$rec"),$failed"
done
