#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
export SLURM_CONF=/vol/slurm/phoenix/slurm.conf PATH=/vol/slurm/phoenix/bindir/bin:$PATH
exec 9>submit.lock
flock -x 9
for bank in byol simclr imagenet50; do
    mkdir -p "$bank"
    if [[ ! -s "$bank/job.id" ]]; then
        sbatch --parsable -p short --nice=80 --chdir=/tmp -c 3 --mem=18G --gres=gpu:a10:1 -t 02:15:00 \
            -J posterior-cs -o "$PWD/$bank/classifier-%j.log" \
            --wrap="OPENBLAS_NUM_THREADS=3 OMP_NUM_THREADS=3 MKL_NUM_THREADS=3 /cs/labs/daphna/tomn/projects/daphna_lab/.venv-vast/bin/python -u '$PWD/run.py' $bank" > "$bank/job.id"
    fi
    echo "$bank $(cat "$bank/job.id")"
done
