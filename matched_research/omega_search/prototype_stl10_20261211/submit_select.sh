#!/usr/bin/env bash
set -eu -o pipefail
cd "$(dirname "$0")"
export SLURM_CONF=/vol/slurm/phoenix/slurm.conf PATH=/vol/slurm/phoenix/bindir/bin:$PATH
exec 9>select.lock
flock -x 9
opt=(--parsable -p short --kill-on-invalid-dep=yes --exclude='creek-[01-02],dumfries-[004-010],binky-[01-05],gringolet-[02-03],incitatus-02,wadi-04' -c 3 --mem=10G)
for m in raw pc typi uherding released_uherding; do
    dep=$(cat bank.id);args=();cmd="bash job.sh study $m";duration=02:00:00
    if [[ $m == *uherding ]]; then
        dep=$(cat raw.id); args=(--array=0-8%2 --gres=gg:g0:1,vmem:8g);cmd="$cmd \$SLURM_ARRAY_TASK_ID";duration=05:00:00
    fi
    [[ -s $m.id ]] || sbatch "${opt[@]}" "${args[@]}" --dependency="afterok:$dep" -t "$duration" -J "stl-$m" -o "$m-%A_%a.log" --wrap="$cmd" > "$m.id"
    echo "$m,$(cat "$m.id")"
done
