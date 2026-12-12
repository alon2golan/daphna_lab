#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
export SLURM_CONF=/vol/slurm/phoenix/slurm.conf PATH=/vol/slurm/phoenix/bindir/bin:$PATH
task() { read -r folder bank label arm < <(sed -n "$(($1+1))p" extra_tasks.txt); }
if [[ "${1:-}" == run ]]; then
    task "$2"
    test -s "../$folder/$bank/evaluation/orders/$label/$arm.npz"
    test "$(wc -l <"../$folder/$bank/native/${label}_$arm.csv")" -ge 5
    exec bash "../$folder/job.sh" "$bank" "$label" "$arm" full
fi
exec 9>logs/lock; flock -x 9
for group in 'clean 0-3' 'human_one 4-5' 'human_two 6-7'; do
    read -r name span <<< "$group"
    file="extra_$name.id"
    [[ ! -s $file ]] || continue
    ready=yes
    for i in $(seq "${span%-*}" "${span#*-}"); do
        task "$i"
        path="../$folder/$bank/native/${label}_$arm.csv"
        if [[ ! -s "$path" ]] || [[ "$(wc -l < "$path")" -lt 5 ]]; then ready=no; fi
    done
    if [[ $ready != yes ]]; then echo "Waiting for the four checkpoints for $group"; continue; fi
    sbatch --parsable -p short --nice=1800 --chdir=/tmp --gres=gpu:a10:1 -c 3 --mem=21G -t 01:20:00 \
        --array="$span%1" -J "more-$name" -o "$PWD/logs/extra-%A_%a.log" \
        --wrap="bash '$PWD/extras.sh' run \$SLURM_ARRAY_TASK_ID" > "$file.pending"
    mv "$file.pending" "$file"
    echo "$group $(cat "$file")"
done
