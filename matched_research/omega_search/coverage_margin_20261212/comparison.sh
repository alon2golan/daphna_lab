#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
export SLURM_CONF=/vol/slurm/phoenix/slurm.conf PATH=/vol/slurm/phoenix/bindir/bin:$PATH
read_choice() { read -r folder bank label arm scope < <(sed -n "$(($1+1))p" comparison_jobs.txt); }
if [[ "${1:-}" == run ]]; then
    read_choice "$2"
    if [[ "$scope" == full ]]; then
        test -s "../$folder/$bank/evaluation/orders/$label/$arm.npz"
        test "$(wc -l <"../$folder/$bank/native/${label}_$arm.csv")" -ge 5
    fi
    exec bash "../$folder/job.sh" "$bank" "$label" "$arm" "$scope"
fi
exec 9>logs/lock; flock -x 9
for group in 'full_clean 0-3' 'full_human 4-5' 'full_joint 6-7' 'noise 8-23'; do
    read -r name span <<< "$group"
    file="compare_$name.id"
    [[ ! -s $file ]] || continue
    ready=yes
    for i in $(seq "${span%-*}" "${span#*-}"); do
        read_choice "$i"
        path="../$folder/$bank/native/${label}_$arm.csv"
        if [[ $scope == full ]] && { [[ ! -s $path ]] || [[ $(wc -l < "$path") -lt 5 ]]; }; then ready=no; fi
    done
    if [[ $ready != yes ]]; then echo "Awaiting $group"; continue; fi
    limit=1
    if [[ $name == noise ]]; then limit=2; fi
    sbatch --parsable -p short --nice=1850 --chdir=/tmp --gres=gpu:a10:1 -c 3 --mem=22G -t 01:20:00 \
        --array="$span%$limit" -J "assess-$name" -o "$PWD/logs/compare-%A_%a.log" \
        --wrap="bash '$PWD/comparison.sh' run \$SLURM_ARRAY_TASK_ID" > "$file.pending"
    mv "$file.pending" "$file"
    echo "$group $(cat "$file")"
done
