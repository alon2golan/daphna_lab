#!/bin/bash
set -euo pipefail
export SLURM_CONF=/vol/slurm/phoenix/slurm.conf PATH=/vol/slurm/phoenix/bindir/bin:$PATH
mkdir -p logs/mpl
exec 9>logs/submit.lock
flock -x 9
send() {
    local tag="$1" mode="$2" jobs="$3" cores="$4" ram="$5"
    shift 5
    args=()
    if [[ -n "${AFTER:-}" ]];then args+=(--dependency="aftercorr:$AFTER" --kill-on-invalid-dep=yes);fi
    if [[ ! -s logs/$tag.id ]];then
        sbatch "${args[@]}" --parsable -p short -c "$cores" --mem="$ram" -t 16:00:00 -J "itai-$tag" \
          --array="$jobs" -o "$PWD/logs/$tag-%A_%a.log" worker.sh "$mode" "$@" >logs/"$tag".id
    fi
    echo "$tag $(cat logs/"$tag".id)"
}
send "$@"
