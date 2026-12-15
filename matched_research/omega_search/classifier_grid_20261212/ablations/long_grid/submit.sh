#!/bin/bash
set -euo pipefail
export SLURM_CONF=/vol/slurm/phoenix/slurm.conf PATH=/vol/slurm/phoenix/bindir/bin:$PATH
mkdir -p logs
mode="$1"
arr="$2"
tag="$3"
shift 3
exec 9>logs/submit.lock
flock -x 9
file=logs/$tag.id
opt=(--gres=gg:g0:1,vmem:12g)
if [[ "$tag" == static* || "$tag" == panel* || "$tag" == fuse* ]]; then opt=(); fi
if [[ -n "${DEP:-}" ]];then opt+=(--dependency="aftercorr:$DEP" --kill-on-invalid-dep=yes); fi
if [[ ! -s "$file" ]]; then
 sbatch --parsable -p short -c 3 --mem=15G -t 16:00:00 -J "ng-$tag" --array="$arr" \
 "${opt[@]}" --exclude='creek-[01-02],dumfries-[004-010],binky-[01-05],gringolet-[02-03],incitatus-02,wadi-04' \
 -o "$PWD/logs/$tag-%A_%a.log" job.sh "$mode" "$@" > "$file"
fi
cat "$file"
