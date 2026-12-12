#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
export SLURM_CONF=/vol/slurm/phoenix/slurm.conf PATH=/vol/slurm/phoenix/bindir/bin:$PATH
exec 9>original_submission.lock
flock -x 9
for bank in byol simclr imagenet50; do
    mkdir -p "original/$bank"
    file="original/$bank/job.id"
    if [[ -s "$file" && ${1:-} == --retry-failed ]]; then
        old_id=$(cat "$file")
        state=$(sacct -n -X -j "$old_id" -o state -P | head -1)
        if [[ "$state" == FAILED || "$state" == OUT_OF_MEMORY || "$state" == NODE_FAIL ]]; then
            mv -n "$file" "original/$bank/job-$old_id.id"
        fi
    fi
    if [[ ! -s "$file" ]]; then
        sbatch --parsable -p short -c 4 --mem=18G -t 01:00:00 --gres=gg:g0:1,vmem:8g \
            --exclude='creek-[01-02],dumfries-[004-010],binky-[01-05],gringolet-[02-03],incitatus-02' \
            --job-name=proto-prior --output="original/$bank/log-%j.txt" \
            --wrap="OPENBLAS_NUM_THREADS=4 OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 /cs/labs/daphna/tomn/projects/daphna_lab/.venv-vast/bin/python -u original.py $bank" > "$file"
    fi
    cat "$file"
done
