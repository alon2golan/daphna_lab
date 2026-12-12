#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
work=$PWD
export SLURM_CONF=/vol/slurm/phoenix/slurm.conf PATH=/vol/slurm/phoenix/bindir/bin:$PATH
exec 9>submission.lock
flock -x 9
mode=$1
for bank in ${2:-cifar stl}; do
    mkdir -p "$bank/jobs"
    count=9
    [[ "$bank" != stl ]] || count=16
    basic=(--parsable --chdir=/cs/labs/daphna/tomn/projects -p short -c 3 --mem=17G -t 08:00:00 --kill-on-invalid-dep=yes --exclude='creek-[01-02],dumfries-[004-010],binky-[01-05],gringolet-[02-03],incitatus-02')
    gpu=(--gres=gg:g0:1,vmem:6g)
    function add(){
        local kind=$1; shift; local rec="$bank/jobs/$kind.id"
        if [[ ! -s "$rec" ]]; then sbatch "${basic[@]}" -J "view-$kind" --output="$work/log-$bank-$kind-%A_%a.txt" "$@" > "$rec"; fi
        cat "$rec"
    }
    case "$mode" in
        base)
            test -s "inputs/$bank/manifest.json"
            add base --array="0-$count%5" "${gpu[@]}" --wrap="bash $work/job.sh controls full_u $bank \$SLURM_ARRAY_TASK_ID && bash $work/job.sh native $bank \$SLURM_ARRAY_TASK_ID base all"
            ;;
        published)
            typi=$(add typi --mem=14G --wrap="bash $work/job.sh controls typiclust $bank")
            req=(--gres=gg:g0:1,vmem:12g --mem=28G)
            [[ "$bank" == cifar ]] || req=("${gpu[@]}")
            rel=$(add released --array="0-$count%3" "${req[@]}" --wrap="bash $work/job.sh controls released $bank \$SLURM_ARRAY_TASK_ID")
            add published --array="0-$count%3" "${gpu[@]}" --dependency="aftercorr:$rel,afterok:$typi" --wrap="bash $work/job.sh native $bank \$SLURM_ARRAY_TASK_ID published all"
            ;;
        test)
            for name in unit neighbor flip permuted; do test -s "$bank/orders/$name.npz"; done
            add test --array="0-$count%5" "${gpu[@]}" --wrap="bash $work/job.sh native $bank \$SLURM_ARRAY_TASK_ID test all"
            ;;
        *) exit 2 ;;
    esac
done
