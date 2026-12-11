#!/bin/bash
set -euo pipefail
cd "$(dirname "$0")"
export PATH=/vol/slurm/phoenix/bindir/bin:$PATH SLURM_CONF=/vol/slurm/phoenix/slurm.conf
cal_order=$1
opts=(--parsable -p short --kill-on-invalid-dep=yes --exclude='incitatus-02,drape-02,gringolet-02,creek-01,dumfries-[004-010],binky-[01-05]')
runner="bash $PWD/job.sh"
prep=$(sbatch "${opts[@]}" --mem=10G -c 2 -t 00:40:00 -J bc-input -o 'input-%j.log' --wrap="$runner prepare")
cal=$(sbatch "${opts[@]}" --dependency="afterok:$prep:$cal_order" --mem=6G -c 1 -t 00:20:00 -J bc-calorder -o 'calorder-%j.log' --wrap="$runner calibrated")
echo "draw_verification=$prep calibrated_attachment=$cal"
allfits=()
calfits=()
for draw in 1 2; do
    for stage in geometry bootstrap margin calibrated; do
        gpu=(--gres=gg:g0:1,vmem:8g)
        dependency="afterok:$prep"
        case $stage in
            geometry) list=0,1,6,7,12,13,18,19 ;;
            bootstrap) list=3,4,9,10,15,16,21,22 ;;
            margin) list=2,8,14,20 ;;
            calibrated) list=5,11,17,23; if [[ $draw == 1 ]]; then list+=,29,35; fi; dependency="afterok:$cal:$geometry_fit" ;;
        esac
        if [[ $stage == bootstrap || $stage == margin ]]; then
            selection_res=()
            if [[ $stage == margin ]]; then selection_res=("${gpu[@]}"); fi
            order=$(sbatch "${opts[@]}" --dependency="$dependency" --array="$list%4" "${selection_res[@]}" --mem=28G -c 3 -t 05:00:00 -J bc-order -o 'order-%A_%a.log' --wrap="$runner select $draw \"\$SLURM_ARRAY_TASK_ID\"")
            dependency="aftercorr:$order"
            echo "draw=$draw $stage order=$order"
        fi
        fit=$(sbatch "${opts[@]}" --dependency="$dependency" --array="$list%4" "${gpu[@]}" --mem=18G -c 3 -t 03:00:00 -J bc-pilot -o 'fit-%A_%a.log' --wrap="$runner fit $draw \"\$SLURM_ARRAY_TASK_ID\"")
        if [[ $stage == geometry ]]; then geometry_fit=$fit; fi
        if [[ $stage != calibrated ]]; then allfits+=("$fit"); else calfits+=("$fit"); fi
        echo "draw=$draw $stage fit=$fit"
    done
done
deps=$(IFS=:;echo "${allfits[*]}")
out=$(sbatch "${opts[@]}" --dependency="afterok:$deps" --mem=8G -c 2 -t 00:35:00 -J bc-three -o 'export-%j.log' --wrap="$runner collect")
full=$(sbatch "${opts[@]}" --dependency="afterok:$out:${calfits[0]}:${calfits[1]}" --mem=8G -c 2 -t 00:35:00 -J bc-four -o 'export-%j.log' --wrap="$runner collect4")
echo "three_reference_export=$out four_reference_export=$full"
