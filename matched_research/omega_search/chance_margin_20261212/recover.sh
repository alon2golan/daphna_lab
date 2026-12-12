#!/usr/bin/env bash
# Resume an interrupted case only when the original Slurm task is terminal.
set -euo pipefail
cd "$(dirname "$0")"
export SLURM_CONF=/vol/slurm/phoenix/slurm.conf PATH=/vol/slurm/phoenix/bindir/bin:$PATH
exec 9>logs/lock; flock -x 9
for case in '3 sym30' '7 asym30'; do
    read -r task label <<< "$case"
    id=$(cat simclr/jobs.id)
    [[ "$id" == 32916052 ]] || exit 1
    path="simclr/$label-retry.id"
    if [[ -s "$path" ]]; then echo "$label resumed $(cat "$path")"; continue; fi
    state=$(sacct -X -j "${id}_${task}" -n -P --format=State | head -1)
    echo "$label $state"
    case "$state" in
      TIMEOUT*|FAILED*|NODE_FAIL*|OUT_OF_MEMORY*|PREEMPTED*) ;;
      *) continue ;;
    esac
    previous=$(sacct -X -n -j "${id}_${task}" -P --format=NodeList |head -1)
    avoid=()
    if [[ "$previous" =~ ^[a-z]+-[0-9]+$ ]]; then avoid=(-x "$previous");fi
    sbatch --parsable -p short --nice=1200 --chdir=/tmp --gres=gpu:a10:1 -c 3 --mem=22G -t 02:00:00 \
       "${avoid[@]}" -J "margin-$label" -o "$PWD/logs/$label-retry-%j.log" \
       --wrap="bash '$PWD/job.sh' simclr $task" > "$path.pending"
    mv "$path.pending" "$path"
    echo "$label new job $(cat "$path")"
done
