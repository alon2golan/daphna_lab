#!/bin/bash
set -euo pipefail
cd "$(dirname "$0")"
export SLURM_CONF=/vol/slurm/phoenix/slurm.conf PATH=/vol/slurm/phoenix/bindir/bin:$PATH
mkdir -p heads
for b in byol simclr imagenet50;do
 for m in released_uherding uherding;do
  dep="fresh/$b.id"; [[ $m != uherding ]] || dep="fresh/full-fit-$b.id"
  f="heads/$b-$m.id"
  if [[ ! -s "$f" ]];then
   sbatch --parsable -p short --kill-on-invalid-dep=yes --dependency="aftercorr:$(cat "$dep")" --array=0-7%3 -c 3 --mem=10G -t 01:30:00 -J "head-$b-$m" -o "heads/$b-$m-%A_%a.log" --wrap="CONTROL_DRIVER=common_head.py bash job.sh $b $m \$SLURM_ARRAY_TASK_ID" > "$f"
  fi
  echo "$b $m $(cat "$f")"
 done
done
