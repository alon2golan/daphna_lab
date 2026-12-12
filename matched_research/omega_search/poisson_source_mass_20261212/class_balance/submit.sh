#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
export SLURM_CONF=/vol/slurm/phoenix/slurm.conf PATH=/vol/slurm/phoenix/bindir/bin:$PATH
exec 9>class_balance/submission.lock
flock -x 9
for bank in simclr imagenet50; do
    file="class_balance/$bank.id"
    if [[ ! -s $file ]]; then
        dep=$(cat "$bank/job.id")
        sbatch --parsable -p short -c 3 --mem=6G -t 00:55:00 --gres=gg:g0:1,vmem:3g --dependency="afterok:$dep" \
            --job-name=poisson-within --output="$PWD/class_balance/$bank-%j.log" \
            --wrap="OPENBLAS_NUM_THREADS=3 OMP_NUM_THREADS=3 /cs/labs/daphna/tomn/projects/daphna_lab/.venv-vast/bin/python -u $PWD/decompose.py $bank maxherding" > "$file"
    fi
    cat "$file"
done
