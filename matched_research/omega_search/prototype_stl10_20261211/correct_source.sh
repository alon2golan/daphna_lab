#!/usr/bin/env bash
set -eu -o pipefail
cd "$(dirname "$0")"
export SLURM_CONF=/vol/slurm/phoenix/slurm.conf PATH=/vol/slurm/phoenix/bindir/bin:$PATH
exec 9>correct.lock
flock -x 9
[[ -s authors_maxherding.npy && -s source_replay.json ]]
for m in heads maxherding; do
    if [[ ! -s $m-preaudit.id ]]; then mv "$m-screen.id" "$m-preaudit.id"; fi
done
if [[ ! -s gate-preaudit.id ]]; then mv gate-screen.id gate-preaudit.id; fi
bash submit_score.sh screen
bash finish.sh screen
