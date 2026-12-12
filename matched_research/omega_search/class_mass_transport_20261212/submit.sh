#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
export SLURM_CONF=/vol/slurm/phoenix/slurm.conf PATH=/vol/slurm/phoenix/bindir/bin:$PATH
mkdir -p logs
exec 9>logs/submission.lock;flock -x 9
if [[ ! -e archive_native.csv ]]; then ln -s ../graph_variance_weight_20261211/archive_native.csv archive_native.csv; fi
for bank in simclr imagenet50 byol; do
    end=9; [[ $bank != imagenet50 ]] || end=8
    for stage in acquire fit; do
        file="logs/$bank-$stage.id"
        options=()
        if [[ $stage == fit ]]; then options+=("--dependency=aftercorr:$(cat "logs/$bank-acquire.id")"); fi
        if [[ ! -s "$file" ]]; then
            sbatch --parsable -p short --kill-on-invalid-dep=yes --gres=gg:g0:1,vmem:8g -c 3 --mem=24G -t 08:00:00 --array="0-$end%4" \
              --exclude='creek-[01-04],dumfries-[004-010],binky-[01-05],gringolet-[02-03],wadi-04,incitatus-02' \
              "${options[@]}" -J "classmass-$bank-$stage" -o "$PWD/logs/$bank-$stage-%A_%a.log" \
              --wrap="bash job.sh $stage $bank \$SLURM_ARRAY_TASK_ID" > "$file.tmp"
            mv "$file.tmp" "$file"
        fi
        echo "$bank $stage $(cat "$file")"
    done
done
