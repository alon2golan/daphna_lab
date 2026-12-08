#!/bin/bash
set -euo pipefail
cd "$(dirname "$0")"
export PATH=/vol/slurm/phoenix/bindir/bin:$PATH SLURM_CONF=/vol/slurm/phoenix/slurm.conf
opts=(--parsable -p short --exclude='drape-02,gringolet-02,creek-01,dumfries-[004-010],binky-[01-05]' --kill-on-invalid-dep=yes)
py=/cs/labs/daphna/tomn/projects/daphna_lab/.venv-vast/bin/python
extract=$(sbatch "${opts[@]}" --gres=gg:g0:1,vmem:8g --mem=12G -c 3 -t 00:45:00 -J simclr-bank -o "simclr-bank-%j.log" --wrap="$py $PWD/simclr_bank.py")
echo "SimCLR extraction $extract"
FEATURE_JOB=$extract bash transfer_submit.sh simclr
bash transfer_literal_submit.sh simclr
prep=$(sbatch "${opts[@]}" --chdir="$PWD/npc_code" --mem=8G -c 1 -t 00:30:00 --dependency="afterok:$extract" -J simclr-npc-input -o "simclr-prep-%j.log" --wrap="bash job.sh simclr prepare")
acq=$(sbatch "${opts[@]}" --chdir="$PWD/npc_code" --array=0-19%3 --gres=gg:g0:1,vmem:8g --mem=24G -c 2 -t 05:00:00 --dependency="afterok:$prep" -J simclr-npc -o "simclr-fit-%A_%a.log" --wrap='bash job.sh simclr run "$SLURM_ARRAY_TASK_ID"')
echo "SimCLR npc prep=$prep acquisition=$acq"
bash transfer_submit.sh simclr "$acq"
