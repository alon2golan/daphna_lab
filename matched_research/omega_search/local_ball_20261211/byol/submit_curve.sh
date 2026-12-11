#!/bin/bash
set -euo pipefail
cd "$(dirname "$0")"
export PATH=/vol/slurm/phoenix/bindir/bin:$PATH SLURM_CONF=/vol/slurm/phoenix/slurm.conf BYOL_DRIVER=run_curve.py
exec 9>submit.lock
flock -x 9
opts=(--parsable -p short --kill-on-invalid-dep=yes --exclude='ampere-01,gringolet-02,creek-01,dumfries-[004-010],binky-[01-05]')
[[ -s prep.jobid ]] || sbatch "${opts[@]}" -J curve-replay -c 3 --mem=20G -t 01:00:00 -o prep-%j.log --wrap='bash job.sh prepare' >prep.jobid
[[ -s select.jobid ]] || sbatch "${opts[@]}" --dependency="afterok:$(cat prep.jobid)" --array=0-19%6 -J curve-select -c 3 --mem=20G -t 04:00:00 -o select-%A_%a.log --wrap='bash job.sh select "$SLURM_ARRAY_TASK_ID"' >select.jobid
[[ -s fit.jobid ]] || sbatch "${opts[@]}" --dependency="aftercorr:$(cat select.jobid)" --array=0-19%6 --gres=gg:g0:1,vmem:8g -c 3 --mem=20G -t 05:00:00 -J curve-fit -o fit-%A_%a.log --wrap='bash job.sh fit "$SLURM_ARRAY_TASK_ID"' >fit.jobid
[[ -s export.jobid ]] || sbatch "${opts[@]}" --dependency="afterok:$(cat fit.jobid)" -c 2 --mem=12G -t 01:00:00 -J curve-csv -o export-%j.log --wrap='bash job.sh collect' >export.jobid
paste prep.jobid select.jobid fit.jobid export.jobid
