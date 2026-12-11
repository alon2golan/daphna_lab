#!/usr/bin/env bash
set -eu -o pipefail
cd "$(dirname "$0")"
export SLURM_CONF=/vol/slurm/phoenix/slurm.conf PATH=/vol/slurm/phoenix/bindir/bin:$PATH
exec 9>bank.lock
flock -x 9
[[ -s bank.id ]] || sbatch --parsable -p short --exclude='creek-[01-02],dumfries-[004-010],binky-[01-05],gringolet-[02-03],incitatus-02' -c 8 --mem=12G -t 03:00:00 -J stl-bank -o bank-%j.log --wrap="OMP_NUM_THREADS=8 /cs/labs/daphna/tomn/projects/daphna_lab/.venv-vast/bin/python -u bank.py" > bank.id
cat bank.id
