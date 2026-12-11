#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
export SLURM_CONF=/vol/slurm/phoenix/slurm.conf PATH=/vol/slurm/phoenix/bindir/bin:$PATH
mkdir -p eval_jobs
exec 8>eval_jobs/submit.lock
flock -x 8
opts=(--parsable -p short --kill-on-invalid-dep=yes --nice=120 --exclude='creek-[01-02],dumfries-[004-010],binky-[01-05],gringolet-[02-03],wadi-04,incitatus-02')
gpu=(--gres=gg:g0:1,vmem:8g -c 3 --mem=16G -t 03:00:00)
submit(){
    local tag=$1; shift
    if [[ ! -s "eval_jobs/$tag.id" ]]; then sbatch "${opts[@]}" -J "gv-$tag" -o "$PWD/eval_jobs/$tag-%A_%a.log" "$@" > "eval_jobs/$tag.id"; fi
    echo "$tag,$(cat "eval_jobs/$tag.id")"
}
dependency(){
    local ids=() file id
    for file in "$@"; do
        [[ -s "$file" ]] || return 1
        read -r id < "$file"
        [[ "$id" =~ ^[0-9]+$ ]] || return 1
        ids+=("$id")
    done
    (IFS=:; echo "afterok:${ids[*]}")
}
case "$1" in
references)
  for b in byol simclr imagenet50; do
    mkdir -p "$b"
    submit "ref-$b" -c 5 --mem=17G -t 01:15:00 --wrap="bash eval_job.sh references $b"
    submit "npc-$b" -c 3 --mem=14G -t 01:30:00 --wrap="bash eval_job.sh npc $b"
  done
  ;;
backfill)
  dep=$(dependency eval_jobs/ref-byol.id eval_jobs/ref-simclr.id eval_jobs/ref-imagenet50.id byol/order.id simclr/order.id imagenet50/order.id)
  submit backfill "${gpu[@]}" --dependency="$dep" --array=0-15%3 --wrap='bash eval_job.sh backfill all "$SLURM_ARRAY_TASK_ID"'
  ;;
screen)
  b=$2; order_job=$(cat "$b/order.id")
  [[ "$order_job" =~ ^[0-9]+$ ]]
  submit "nn-$b" --dependency="afterok:$order_job" -c 4 --mem=15G -t 01:00:00 --wrap="bash eval_job.sh candidates $b"
  end=29; [[ "$b" != imagenet50 ]] || end=26
  dep=$(dependency "$b/order.id" "eval_jobs/nn-$b.id" "eval_jobs/ref-$b.id")
  submit "screen-$b" "${gpu[@]}" --dependency="$dep" --array="0-$end%3" --wrap="bash eval_job.sh screen $b \$SLURM_ARRAY_TASK_ID"
  ;;
full)
  b=$2;m=$3;indices=$4;tag=$5
  [[ "$m" == spectral_max || "$m" == spectral_pc || "$m" == spectral_direct ]]
  [[ "$indices" =~ ^[0-9,]+$ && "$tag" =~ ^[a-z0-9_-]+$ ]]
  dep=$(dependency "$b/order.id" "eval_jobs/nn-$b.id" "eval_jobs/ref-$b.id")
  submit "full-$b-$m-$tag" "${gpu[@]}" --dependency="$dep" --array="${indices}%2" --wrap="bash eval_job.sh full $b \$SLURM_ARRAY_TASK_ID $m"
  ;;
*) exit 2;;
esac
