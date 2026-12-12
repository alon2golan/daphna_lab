#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
export SLURM_CONF=/vol/slurm/phoenix/slurm.conf PATH=/vol/slurm/phoenix/bindir/bin:$PATH
exec 9>first_choice.lock
flock -x 9
if [[ ! -s first_choice_replay.id ]]; then
    sbatch --parsable -p short -c 2 --mem=10G -t 00:20:00 --chdir=/tmp --nice=100 -J shared-first \
      -o "$PWD/first_choice-%j.log" --wrap="bash '$PWD/job.sh' explain" > first_choice_replay.id
fi
cat first_choice_replay.id
