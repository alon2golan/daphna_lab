#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
export SLURM_CONF=/vol/slurm/phoenix/slurm.conf PATH=/vol/slurm/phoenix/bindir/bin:$PATH
exec 9>logs/parent_replay.lock
flock -x 9
dest=logs/parent-replay-imagenet50-probcover.id
if [[ ! -s "$dest" ]]; then
    sbatch --parsable -p short --nice=100 -c 3 --mem=27G --gres=gpu:a10:1 -t 02:00:00 -J 'hh-parent-img-pc' \
      -o "$PWD/logs/parent-replay-%j.log" --wrap="bash job.sh image_parent_replay.py" >"$dest"
fi
cat "$dest"
