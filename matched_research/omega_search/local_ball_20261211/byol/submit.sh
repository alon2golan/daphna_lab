#!/bin/bash
set -euo pipefail
cd "$(dirname "$0")"
export PATH=/vol/slurm/phoenix/bindir/bin:$PATH SLURM_CONF=/vol/slurm/phoenix/slurm.conf
exec 9>submit.lock
flock -x 9
method=${1:-local_ball}
case "$method" in local_ball|density_vote) ;; *) exit 2 ;; esac
if [[ -s method.txt ]]; then
  [[ $(cat method.txt) == "$method" ]] || { echo "Study already bound to another method" >&2; exit 1; }
elif [[ -s select.jobid && "$method" != local_ball ]]; then
  echo "Existing legacy study is local_ball" >&2; exit 1
else
  echo "$method" > method.txt
fi
opts=(--parsable -p short --kill-on-invalid-dep=yes --exclude='ampere-01,gringolet-02,creek-01,dumfries-[004-010],binky-[01-05]')
if [[ ! -s select.jobid ]]; then
  sbatch "${opts[@]}" -J "$method-byol" -c 3 --mem=36G -t 12:00:00 -o select-%j.log --wrap='bash job.sh select' > select.jobid
fi
if [[ ! -s fit.jobid ]]; then
  sbatch "${opts[@]}" --dependency="afterok:$(cat select.jobid)" --array=0-9%6 --gres=gg:g0:1,vmem:8g -c 3 --mem=20G -t 05:00:00 -J "$method-fit" -o fit-%A_%a.log --wrap='bash job.sh fit "$SLURM_ARRAY_TASK_ID"' > fit.jobid
fi
if [[ ! -s export.jobid ]]; then
  sbatch "${opts[@]}" --dependency="afterok:$(cat fit.jobid)" -c 2 --mem=12G -t 01:00:00 -J "$method-csv" -o export-%j.log --wrap='bash job.sh collect' > export.jobid
fi
paste select.jobid fit.jobid export.jobid
