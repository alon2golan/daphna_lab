#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
export SLURM_CONF=/vol/slurm/phoenix/slurm.conf PATH=/vol/slurm/phoenix/bindir/bin:$PATH
exec 9>submission.lock
flock -x 9
for bank in byol simclr imagenet50; do
    mkdir -p "$bank"
    if [[ ! -s "$bank/job.id" ]]; then
        sbatch --parsable -p short -c 4 --mem=14G -t 00:45:00 --job-name=asym-proto \
            --exclude='creek-[01-02],dumfries-[004-010],binky-[01-05],gringolet-[02-03],incitatus-02' \
            --output="$bank/run-%j.log" \
            --wrap="OPENBLAS_NUM_THREADS=4 OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 /cs/labs/daphna/tomn/projects/daphna_lab/.venv-vast/bin/python -u measure.py $bank" > "$bank/job.id"
    fi
    echo "$bank $(cat "$bank/job.id")"
done
