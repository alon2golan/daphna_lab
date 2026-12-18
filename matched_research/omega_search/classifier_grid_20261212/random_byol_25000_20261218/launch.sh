#!/bin/bash
set -euo pipefail
export SLURM_CONF=/vol/slurm/phoenix/slurm.conf PATH=/vol/slurm/phoenix/bindir/bin:$PATH
mkdir -p logs/mpl scores
exec 9>logs/launch.lock
flock -x 9
for kind in "$@"; do
    gpu=()
    case "$kind" in
        panel) ids=0-1 ;;
        itai) ids=0-29%30 ;;
        mlp|supervised)
            ids=0-101%8
            gpu=(--gres=gg:g0:1,vmem:12g --exclude='creek-[01-02],dumfries-[004-010],binky-[01-05],gringolet-[02-03],incitatus-02,wadi-04')
            ;;
        *) exit 1 ;;
    esac
    if [[ ! -s logs/$kind.id ]]; then
        sbatch --parsable -p short -c 1 --mem=12G -t 12:00:00 --nice=150 -J "r25-$kind" \
          --array="$ids" "${gpu[@]}" -o "$PWD/logs/$kind-%A_%a.log" worker.sh "$kind" > "logs/$kind.id"
    fi
    echo "$kind $(cat logs/$kind.id)"
done
