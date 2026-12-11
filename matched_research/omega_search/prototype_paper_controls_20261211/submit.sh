#!/bin/bash
set -euo pipefail
cd "$(dirname "$0")"
export SLURM_CONF=/vol/slurm/phoenix/slurm.conf PATH=/vol/slurm/phoenix/bindir/bin:$PATH
opts=(--parsable -p short --kill-on-invalid-dep=yes --exclude='creek-[01-04],dumfries-[004-010],binky-[01-05],gringolet-02,incitatus-02' -c 3 -t 10:00:00)
gpu=(--gres=gg:g0:1,vmem:12g --mem=28G)
run() {
  local k=$1;shift
  if [[ ! -s "$k.id" ]]; then sbatch "${opts[@]}" -J "$k" -o "$k-%A_%a.log" "$@" > "$k.id"; fi
  cat "$k.id"
}
cases='set -- clean sym20 sym30 sym40 sym50 cifar100n; shift "$SLURM_ARRAY_TASK_ID";'
exec 9>submit.lock
flock -x 9
t=$(run paper-ty --mem=20G --wrap='bash job.sh typi simclr')
for b in byol simclr imagenet50; do
  last=5; [[ $b != imagenet50 ]] || last=4
  pc=$(run "$b-pc" "${gpu[@]}" --array="0-$last%3" --wrap="$cases bash job.sh fit $b \$1 pc_calibrated")
  echo "$b pc $pc"
  [[ $b != byol ]] || continue
  dep=(); [[ $b != simclr ]] || dep=(--dependency="afterok:$t")
  ty=$(run "$b-ty-fit" "${gpu[@]}" "${dep[@]}" --array="0-$last%3" --wrap="$cases bash job.sh fit $b \$1 typiclust")
  u=$(run "$b-u-order" "${gpu[@]}" --array="0-$last%2" --wrap="$cases bash job.sh acquire $b \$1")
  f=$(run "$b-u-fit" "${gpu[@]}" --dependency="aftercorr:$u" --array="0-$last%3" --wrap="$cases bash job.sh fit $b \$1 released_uherding")
  echo "$b ty=$ty u=$u fit=$f"
done
echo "typiclust=$t"
