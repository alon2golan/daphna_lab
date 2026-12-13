#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
export SLURM_CONF=/vol/slurm/phoenix/slurm.conf PATH=/vol/slurm/phoenix/bindir/bin:$PATH
mkdir -p logs
exec 9>logs/launch.lock; flock -x 9
ref=../graph_variance_weight_20261211
if [[ ! -f archive_native.csv ]];then cp "$ref/archive_native.csv" . ;fi
for bank in byol simclr imagenet50;do
    mkdir -p "$bank"
    if [[ ! -f "$bank/evaluation_manifest.json" ]]; then
        cp "$ref/$bank/evaluation_manifest.json" "$bank/"
    fi
    cmp "$ref/$bank/evaluation_manifest.json" "$bank/evaluation_manifest.json"
done
group="${1:-extend}"
[[ "$group" =~ ^[a-z0-9_]+$ && -s "$group.txt" ]]
count=$(wc -l < "$group.txt")
resources=(--gres=gpu:a10:1)
if [[ "$group" == prepare ]];then
    resources=()
    mkdir -p other
    if [[ ! -e other/archive_native.csv ]];then cp other_controls.csv other/archive_native.csv;fi
    cmp other_controls.csv other/archive_native.csv
elif [[ "$group" == selfvote ]];then
    test -s extend.id
    resources+=("--dependency=afterany:$(cat extend.id)")
elif [[ "$group" == encoders ]];then
    test -s prepare.id
    resources+=("--dependency=afterok:$(cat prepare.id)" --kill-on-invalid-dep=yes)
elif [[ "$group" == humanradius ]];then
    test -s stress.id
    resources+=("--dependency=afterany:$(cat stress.id)")
elif [[ "$group" == asymmetric ]];then
    # Verify all of the completed four-point screens directly. Let the
    # higher-priority radius jobs go first.
    while read -r bank condition method; do
        test "$(wc -l < "$bank/native/${condition}_${method}.csv")" -ge 5
    done < asymmetric.txt
    test -s radiusmlp.id
    resources+=("--dependency=afterany:$(cat radiusmlp.id)")
elif [[ "$group" == ballnoise ]];then
    test -s otherball.id
    resources+=("--dependency=afterany:$(cat otherball.id)")
fi
if [[ ! -s "$group.id" ]];then
    limit=01:20:00
    if [[ "$group" == validu ]];then limit=00:28:00;fi
    if [[ "$group" == validation ]];then limit=00:55:00;fi
    if [[ "$group" == ablate || "$group" == followmax ]];then limit=00:18:00;fi
    if [[ "$group" == commfull || "$group" == rivalfull || "$group" == quadratic || "$group" == quadfull ]];then limit=00:20:00;fi
    if [[ -n "${STUDY_CUTOFF:-}" ]];then resources+=("--deadline=$STUDY_CUTOFF");fi
    sbatch --parsable -p short --nice=2300 --chdir=/tmp "${resources[@]}" -c 3 --mem=25G -t "$limit" \
        --array="0-$((count-1))%${2:-3}" -J "plug-$group" -o "$PWD/logs/$group-%A_%a.log" \
        --wrap="bash '$PWD/job.sh' '$group' \$SLURM_ARRAY_TASK_ID" > "$group.id.pending"
    mv "$group.id.pending" "$group.id"
fi
cat "$group.id"
