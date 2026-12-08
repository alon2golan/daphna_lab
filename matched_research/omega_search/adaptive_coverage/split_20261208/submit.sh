#!/bin/bash
set -euo pipefail
cd "$(dirname "$0")"
export PATH="/vol/slurm/phoenix/bindir/bin:$PATH" SLURM_CONF=/vol/slurm/phoenix/slurm.conf
end=119
if [[ $(basename "$PWD") == byol_literal ]]; then end=49; fi
opts=(--parsable -p short --exclude='creek-01,dumfries-[004-010],binky-[01-05]' --kill-on-invalid-dep=yes)
prep=$(sbatch "${opts[@]}" --mem=10G -c 1 -t 00:30:00 -J covsplit-prep -o prep-%j.log --wrap='bash job.sh prepare')
sel=$(sbatch "${opts[@]}" --dependency="afterok:$prep" --array="0-$end%8" --mem=20G -c 3 -t 04:00:00 -J covsplit-sel -o sel-%A_%a.log --wrap='bash job.sh select "$SLURM_ARRAY_TASK_ID"')
fit=$(sbatch "${opts[@]}" --dependency="aftercorr:$sel" --array="0-$end%6" --gres=gg:g0:1,vmem:8g --mem=20G -c 3 -t 05:00:00 -J covsplit-fit -o fit-%A_%a.log --wrap='bash job.sh fit "$SLURM_ARRAY_TASK_ID"')
exp=$(sbatch "${opts[@]}" --dependency="afterok:$fit" --mem=12G -c 2 -t 01:00:00 -J covsplit-exp -o export-%j.log --wrap='bash job.sh collect')
echo "prepare=$prep select=$sel fits=$fit export=$exp"
