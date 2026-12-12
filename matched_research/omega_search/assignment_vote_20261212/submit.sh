#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
export SLURM_CONF=/vol/slurm/phoenix/slurm.conf PATH=/vol/slurm/phoenix/bindir/bin:$PATH
mkdir -p logs
exec 9>logs/submission.lock;flock -x 9
[[ -e archive_native.csv ]] || ln -s ../graph_variance_weight_20261211/archive_native.csv archive_native.csv
for bank in simclr imagenet50 byol; do
    last=39; [[ $bank != imagenet50 ]] || last=35
    for stage in prepare acquire fit; do
        file="logs/$bank-$stage.id"
        case $stage in
            prepare) dependency="afterok:$(cat "logs/cluster-$bank.id")";options=(-c 3 --mem=15G -t 02:00:00);;
            acquire) dependency="afterok:$(cat "logs/$bank-prepare.id")";options=(-c 3 --mem=15G -t 04:00:00 --array="0-$last%8");;
            fit) dependency="aftercorr:$(cat "logs/$bank-acquire.id")";options=(--gres=gg:g0:1,vmem:8g -c 3 --mem=20G -t 04:00:00 --array="0-$last%6" --exclude='creek-[01-04],dumfries-[004-010],binky-[01-05],gringolet-[02-03],wadi-04,incitatus-02');;
        esac
        if [[ ! -s "$file" ]]; then
            sbatch --parsable -p short --dependency="$dependency" --kill-on-invalid-dep=yes "${options[@]}" \
              -J "vote-$bank-$stage" -o "$PWD/logs/$bank-$stage-%A_%a.log" \
              --wrap="bash job.sh $stage $bank \${SLURM_ARRAY_TASK_ID:-0}" > "$file.tmp"
            mv "$file.tmp" "$file"
        fi
        echo "$bank $stage $(cat "$file")"
    done
done
