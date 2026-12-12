#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
export SLURM_CONF=/vol/slurm/phoenix/slurm.conf PATH=/vol/slurm/phoenix/bindir/bin:$PATH
mkdir -p logs
exec 9>logs/submit.lock
flock -x 9
stage=$1
shift
banks=(byol simclr imagenet50 barlow moco)
if (( $# ));then banks=("$@");fi
for bank in "${banks[@]}";do
  file=logs/"$bank-$stage.id"
  if [[ ! -s "$file" ]];then
    args=(--parsable --chdir=/tmp -p short -c 4 --mem=12G -t 00:40:00 -J "npc-$stage-$bank" -o "$PWD/logs/$bank-$stage-%A_%a.log")
    task="bash '$PWD/job.sh' $stage $bank"
    if [[ $stage != npc_data ]];then
      if [[ ! -s "$bank/histories.csv" ]];then
        args+=(--dependency="afterok:$(cat logs/$bank-npc_data.id)" --kill-on-invalid-dep=yes)
      fi
      if [[ $stage == train_mlp ]];then
        end=9
        if [[ $bank == imagenet50 ]];then end=8;fi
        args+=(--array="0-$end%2" --gres=gg:g0:1,vmem:8g --exclude='creek-[01-02],dumfries-[004-010],binky-[01-05],gringolet-[02-03],incitatus-02,wadi-04')
        task+=" \$SLURM_ARRAY_TASK_ID"
      else
        test "$stage" = readouts
      fi
    fi
    sbatch "${args[@]}" --wrap="$task" > "$file.pending"
    mv "$file.pending" "$file"
  fi
  echo "$bank $stage $(cat "$file")"
done
