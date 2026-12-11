#!/usr/bin/env bash
set -eu -o pipefail
cd "$(dirname "$0")"
export SLURM_CONF=/vol/slurm/phoenix/slurm.conf PATH=/vol/slurm/phoenix/bindir/bin:$PATH
exec 9>score.lock
flock -x 9
opt=(--parsable -p short --kill-on-invalid-dep=yes --exclude='creek-[01-02],dumfries-[004-010],binky-[01-05],gringolet-[02-03],incitatus-02,wadi-04' -c 3 --mem=12G)
stage=${1:-screen}
for m in heads maxherding probcover pc_calibrated typiclust uherding released_uherding; do
    case "$m" in heads|maxherding) src=raw;;probcover|pc_calibrated) src=pc;;typiclust) src=typi;;*) src=$m;;esac
    if [[ $m == heads || $m == maxherding ]]; then
        if [[ ! -s source_replay.json || ! -s authors_maxherding.npy ]]; then src=replay; fi
    fi
    dep=$(cat "$src.id")
    if [[ "$m" == heads ]]; then
        args=();cmd="bash job.sh score heads $stage";dur=01:00:00
    else
        case "$m" in maxherding) n=0;;probcover) n=1;;pc_calibrated) n=2;;typiclust) n=3;;uherding) n=4;;released_uherding) n=5;;esac
        args=(--array=0-8%2 --gres=gg:g0:1,vmem:8g)
        cmd="bash job.sh score fit $stage \$((6*SLURM_ARRAY_TASK_ID+$n))";dur=02:00:00
    fi
    id="$m-$stage.id"
    [[ -s "$id" ]] || sbatch "${opt[@]}" "${args[@]}" --dependency="afterok:$dep" -t "$dur" -J "stl-$stage" -o "$m-$stage-%A_%a.log" --wrap="$cmd" > "$id"
    echo "$m,$(cat "$id")"
done
