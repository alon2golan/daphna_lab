#!/bin/bash
set -euo pipefail
cd "$(dirname "$0")"
export PATH=/vol/slurm/phoenix/bindir/bin:$PATH SLURM_CONF=/vol/slurm/phoenix/slurm.conf
opts=(--parsable -p short --kill-on-invalid-dep=yes --exclude='incitatus-02,drape-02,gringolet-02,creek-01,dumfries-[004-010],binky-[01-05]')
run="bash $PWD/job.sh"
prep=$(sbatch "${opts[@]}" --mem=38G -c 4 -t 04:00:00 -J s40-geom -o 'geometry-%j.log' --wrap="$run prepare")
setup=$(sbatch "${opts[@]}" --dependency="afterok:$prep" --mem=28G -c 3 -t 04:00:00 -J s40-control -o 'setup-%j.log' --wrap="$run setup")
cal=$(sbatch "${opts[@]}" --dependency="afterok:$setup" --mem=20G -c 4 -t 03:00:00 -J s40-cal -o 'cal-%j.log' --wrap="$run calibrate")
echo "subpool_geometry=$prep fixed_controls_and_linear_replay=$setup radius_calibration=$cal"
fits=()
for stage in baseline calibrated margin curves; do
    case "$stage" in
        baseline) list=0,2,7,9,14,16,21,23,28,30,35,37; dep="afterok:$setup" ;;
        calibrated) list=3,10,17,24,31,38; dep="afterok:$cal" ;;
        margin) list=1,8,15,22,29,36; dep="afterok:$prep" ;;
        curves) list=4-6,11-13,18-20,25-27,32-34,39-41; dep="afterok:$setup" ;;
    esac
    if [[ $stage == margin || $stage == curves ]]; then
        res=()
        if [[ $stage == margin ]]; then res+=(--gres=gg:g0:1,vmem:8g); fi
        sel=$(sbatch "${opts[@]}" --dependency="$dep" --array="$list%3" "${res[@]}" --mem=22G -c 3 -t 05:00:00 -J s40-select -o 'order-%A_%a.log' --wrap="$run select \"\$SLURM_ARRAY_TASK_ID\"")
        dep="aftercorr:$sel"
        echo "$stage order=$sel"
    fi
    fit=$(sbatch "${opts[@]}" --dependency="$dep" --array="$list%3" --gres=gg:g0:1,vmem:8g --mem=15G -c 3 -t 03:00:00 -J s40-fit -o 'fit-%A_%a.log' --wrap="$run fit \"\$SLURM_ARRAY_TASK_ID\"")
    fits+=("$fit")
    echo "$stage fit=$fit"
done
deps=$(IFS=:;echo "${fits[*]}")
out=$(sbatch "${opts[@]}" --dependency="afterok:$deps" --mem=6G -c 1 -t 00:40:00 -J s40-audit -o 'export-%j.log' --wrap="$run collect")
echo "audited_export=$out"
