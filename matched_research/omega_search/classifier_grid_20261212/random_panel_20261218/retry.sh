#!/bin/bash
set -euo pipefail
export SLURM_CONF=/vol/slurm/phoenix/slurm.conf PATH=/vol/slurm/phoenix/bindir/bin:$PATH
for kind in "$@"; do
    id=$(cat "logs/$kind.id")
    failed=$(sacct -X -j "$id" -nP -o JobIDRaw,JobID%40,State | awk -F'|' '$3=="FAILED" && $2 ~ /_[0-9]+$/ {split($2,i,"_");print i[2]}' | sort -nu | paste -sd, -)
    if [[ -n "$failed" ]];then
        echo "$kind failed $failed"
        cap=8
        if [[ "$kind" == itai ]];then cap=35;fi
        SUFFIX="-retry-$id" ARRAY="$failed%$cap" bash launch.sh "$kind"
    fi
done
