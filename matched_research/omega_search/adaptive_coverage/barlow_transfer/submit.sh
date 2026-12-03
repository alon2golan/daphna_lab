#!/bin/bash
set -euo pipefail
cd "$(dirname "$0")"
bash job.sh prepare
common=(--parsable -p short --exclude='creek-01,dumfries-[004-010]')
build=$(sbatch "${common[@]}" --mem=36G -c 8 --time=03:30:00 -J barlow-geom -o 'geometry-%j.log' --wrap='bash job.sh geometry')
geom=(--dependency="afterok:$build" --kill-on-invalid-dep=yes)
sel=$(sbatch "${common[@]}" "${geom[@]}" --array=0-22%6 --mem=24G -c 3 --time=02:30:00 -J barlow-select -o 'select-%A_%a.log' --wrap='bash job.sh select "$SLURM_ARRAY_TASK_ID"')
us=$(sbatch "${common[@]}" "${geom[@]}" --array=0-9%4 --gres=gg:g0:1,vmem:8g --mem=24G -c 2 --time=03:30:00 -J barlow-u -o 'u-%A_%a.log' --wrap='bash job.sh margin "$SLURM_ARRAY_TASK_ID"')
for source in "$sel" "$us"; do
    indices=""
    for ((i=0; i<60; i++)); do
        if [[ $source == "$us" && $((i%6)) != 4 ]] || [[ $source == "$sel" && $((i%6)) == 4 ]]; then
            continue
        fi
        indices="${indices:+$indices,}$i"
    done
    dep=(--dependency="afterok:$source" --kill-on-invalid-dep=yes)
    nn=$(sbatch "${common[@]}" "${dep[@]}" --array="${indices}%6" --mem=8G -c 3 --time=00:45:00 -J barlow-nn -o 'nn-%A_%a.log' --wrap='bash job.sh nn "$SLURM_ARRAY_TASK_ID"')
    mlp=$(sbatch "${common[@]}" "${dep[@]}" --array="${indices}%4" --gres=gg:g0:1,vmem:8g --mem=20G -c 2 --time=02:00:00 -J barlow-mlp -o 'mlp-%A_%a.log' --wrap='bash job.sh screen "$SLURM_ARRAY_TASK_ID"')
    echo "geometry=$build selection=$source nearest=$nn fits=$mlp"
done
