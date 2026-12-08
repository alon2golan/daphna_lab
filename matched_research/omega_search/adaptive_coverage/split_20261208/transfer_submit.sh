#!/bin/bash
# Submit two encoder transfers. NPC labels are produced by their released acquisition jobs.
set -euo pipefail
cd "$(dirname "$0")"
export PATH=/vol/slurm/phoenix/bindir/bin:$PATH SLURM_CONF=/vol/slurm/phoenix/slurm.conf
bank=$1
npc_job=${2:-}
work=$PWD/$bank
mkdir -p "$work"
common=(--parsable -p short --chdir="$work" --exclude='gringolet-02,creek-01,dumfries-[004-010],binky-[01-05]' --kill-on-invalid-dep=yes)
runner="bash $PWD/transfer_job.sh $bank"
if [[ $bank != barlow && $bank != moco && $bank != simclr ]]; then exit 2; fi
if [[ -z "$npc_job" ]]; then
    predep=()
    if [[ -n "${FEATURE_JOB:-}" ]]; then predep+=(--dependency="afterok:$FEATURE_JOB"); fi
    prep=$(sbatch "${common[@]}" "${predep[@]}" --mem=38G -c 8 -t 04:00:00 -J "$bank-geom" -o 'prep-%j.log' --wrap="$runner prepare")
    seed=$(sbatch "${common[@]}" --dependency="afterok:$prep" --array=0-2%3 -c 3 --mem=26G -t 03:00:00 -J "$bank-start" -o 'start-%A_%a.log' --wrap="$runner select \"\$SLURM_ARRAY_TASK_ID\"")
    fitdeps=()
    for stage in current margin experimental; do
        selection=()
        fits=()
        for ((i=0;i<200;i++)); do
            m=$((i%20))
            if [[ $stage == current && $m -le 5 && $m -ne 3 ]]; then
                fits+=("$i")
                if [[ $m -eq 4 || $m -eq 5 ]]; then selection+=("$i"); fi
            elif [[ $stage == margin && $m -eq 3 ]] || [[ $stage == experimental && $m -ge 8 ]]; then
                fits+=("$i"); selection+=("$i")
            fi
        done
        res=(--mem=26G -c 3)
        if [[ $stage == margin ]]; then res+=(--gres=gg:g0:1,vmem:8g); fi
        list=$(IFS=,; echo "${selection[*]}")
        sel=$(sbatch "${common[@]}" "${res[@]}" --array="$list%6" --dependency="afterok:$seed" -t 05:00:00 -J "$bank-$stage" -o 'order-%A_%a.log' --wrap="$runner select \"\$SLURM_ARRAY_TASK_ID\"")
        list=$(IFS=,; echo "${fits[*]}")
        fit=$(sbatch "${common[@]}" --array="$list%4" --gres=gg:g0:1,vmem:8g --mem=18G -c 3 -t 05:00:00 --dependency="afterok:$sel" -J "$bank-fit" -o 'fit-%A_%a.log' --wrap="$runner fit \"\$SLURM_ARRAY_TASK_ID\"")
        fitdeps+=("$fit")
        echo "$bank prepare=$prep start=$seed stage=$stage order=$sel fit=$fit"
    done
    printf '%s\n' "${fitdeps[@]}" > "$work/transfer-fit-ids"
    echo "$prep" > "$work/transfer-prep-id"
else
    indices=()
    for ((i=0;i<200;i++)); do if [[ $((i%20)) == 6 || $((i%20)) == 7 ]]; then indices+=("$i"); fi; done
    list=$(IFS=,; echo "${indices[*]}")
    prep=$(cat "$work/transfer-prep-id")
    fit=$(sbatch "${common[@]}" --array="$list%4" --gres=gg:g0:1,vmem:8g --mem=18G -c 3 -t 05:00:00 --dependency="afterok:$npc_job:$prep" -J "$bank-npcfit" -o 'fit-%A_%a.log' --wrap="$runner fit \"\$SLURM_ARRAY_TASK_ID\"")
    deps=$(paste -sd: "$work/transfer-fit-ids")
    exportjob=$(sbatch "${common[@]}" --mem=8G -c 2 -t 00:30:00 --dependency="afterok:$fit:$deps" -J "$bank-export" -o 'export-%j.log' --wrap="$runner collect")
    echo "$bank npc_fit=$fit final_export=$exportjob"
fi
