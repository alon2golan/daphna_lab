#!/bin/bash
set -euo pipefail
export SLURM_CONF=/vol/slurm/phoenix/slurm.conf PATH=/vol/slurm/phoenix/bindir/bin:$PATH
mkdir -p logs
exec 9>logs/submit.lock
flock -x 9
launch() {
    local name="$1"
    shift
    if [[ ! -s "logs/$name.id" ]];then
        sbatch -p short --parsable --exclude='arion-02,wadi-[04-05],gringolet-05,creek-[01-02],dumfries-[004-010],binky-[01-05],gringolet-[02-03],incitatus-02' \
          --kill-on-invalid-dep=yes -J "mix-$name" -o "$PWD/logs/$name-%A_%a.log" "$@" worker.sh "$name" > "logs/$name.id"
    fi
    echo "$name $(cat logs/$name.id)"
}
fit=(-c 2 --mem=9G --gres=gg:g0:1,vmem:12g -t 05:00:00)
launch validation "${fit[@]}" --array=0-2%3
launch lock -c 1 --mem=1G -t 00:10:00 --dependency="afterok:$(cat logs/validation.id)"
launch test "${fit[@]}" --array=0-8%3 --dependency="afterok:$(cat logs/lock.id)"
