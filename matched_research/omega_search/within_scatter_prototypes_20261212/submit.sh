#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
export SLURM_CONF=/vol/slurm/phoenix/slurm.conf PATH=/vol/slurm/phoenix/bindir/bin:$PATH
mkdir -p logs
exec 9>logs/submission.lock;flock -x 9
stage=$1
for bank in simclr byol imagenet50; do
  file="logs/$stage-$bank.id"
  if [[ ! -s $file ]]; then
    args=();task="prepare $bank";c=6
    if [[ $stage != prepare ]]; then
        last=9; [[ $bank != imagenet50 ]] || last=8
        args+=("--dependency=afterok:$(cat "logs/prepare-$bank.id")" --kill-on-invalid-dep=yes "--array=0-$last%5")
        task="$stage $bank \${SLURM_ARRAY_TASK_ID}";c=5
    fi
    sbatch --parsable -p short -c "$c" --mem=17G -t 04:00:00 "${args[@]}" -J "scatter-$stage-$bank" \
      -o "$PWD/logs/$stage-$bank-%A_%a.log" --wrap="bash job.sh $task" > "$file.tmp"
    mv "$file.tmp" "$file"
  fi
  echo "$bank $stage $(cat "$file")"
done
