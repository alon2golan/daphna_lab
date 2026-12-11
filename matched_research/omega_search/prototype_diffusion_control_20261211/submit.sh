#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
export SLURM_CONF=/vol/slurm/phoenix/slurm.conf PATH=/vol/slurm/phoenix/bindir/bin:$PATH
exec 9>submit.lock
flock -x 9
for bank in byol simclr imagenet50 stl10; do
    mkdir -p "$bank"
    if [[ ! -s "$bank/job.id" ]]; then
        sbatch --parsable -p short -J graph-readout -c 4 --mem=16G --gres=gg:g0:1,vmem:8g -t 01:30:00 --exclude='gringolet-[02-03],creek-[01-02],dumfries-[004-010],binky-[01-05]' -o "$bank/graph-%j.log" --wrap="OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4 /cs/labs/daphna/tomn/projects/daphna_lab/.venv-vast/bin/python -u diffusion.py $bank" > "$bank/job.id"
    fi
    echo "$bank,$(cat "$bank/job.id")"
done
