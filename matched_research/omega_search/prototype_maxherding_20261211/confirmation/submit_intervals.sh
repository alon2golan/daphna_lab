#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
export SLURM_CONF=/vol/slurm/phoenix/slurm.conf PATH=/vol/slurm/phoenix/bindir/bin:$PATH
record=${INTERVALS_SUBMISSION_RECORD:-test-intervals.id}
if [[ ! -s "$record" ]]; then
 sbatch --parsable -p short -J max-fresh-ci -c 4 --mem=19G -t 01:00:00 --array=0-2%2 --nice=150 --exclude='creek-[01-02],dumfries-[004-010],binky-[01-05],gringolet-[02-03],wadi-04,incitatus-02' -o "$PWD/test-intervals-%A_%a.log" --wrap='case "$SLURM_ARRAY_TASK_ID" in 0) bank=byol;; 1) bank=simclr;; 2) bank=imagenet50;; esac; STUDY_DRIVER=intervals.py bash job.sh "$bank"' > "$record"
fi
cat "$record"
