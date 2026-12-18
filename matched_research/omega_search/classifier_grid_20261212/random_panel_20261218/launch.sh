#!/bin/bash
set -euo pipefail
export SLURM_CONF=/vol/slurm/phoenix/slurm.conf PATH=/vol/slurm/phoenix/bindir/bin:$PATH
mkdir -p logs/mpl scores
exec 9>logs/launch.lock
flock -x 9
for kind in "$@"; do
    gpu=()
    mem=9G
    tag="$kind${SUFFIX:-}"
    case "$kind" in
        panel) ids=0-26%12 ;;
        itai) ids=0-161%70; mem=6G ;;
        mlp|supervised)
            ids=0-161%9
            if [[ "$kind" == supervised ]];then ids=0-287%5;fi
            gpu=(--gres=gg:g0:1,vmem:12g)
            ;;
        *) exit 1 ;;
    esac
    if [[ ! -s logs/$tag.id ]]; then
        sbatch --parsable -p short -c 1 --mem="$mem" -t 16:00:00 --nice=150 -J "rand-$kind" \
          --exclude='arion-02,wadi-05,gringolet-05,creek-[01-02],dumfries-[004-010],binky-[01-05],gringolet-[02-03],incitatus-02,wadi-04' \
          --array="${ARRAY:-$ids}" "${gpu[@]}" -o "$PWD/logs/$kind-%A_%a.log" worker.sh "$kind" > "logs/$tag.id"
    fi
    echo "$tag $(cat logs/$tag.id)"
done
