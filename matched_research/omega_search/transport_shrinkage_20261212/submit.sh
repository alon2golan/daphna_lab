#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
export SLURM_CONF=/vol/slurm/phoenix/slurm.conf PATH=/vol/slurm/phoenix/bindir/bin:$PATH
mkdir -p logs
exec 9>logs/submission.lock
flock -x 9
python=/cs/labs/daphna/tomn/projects/daphna_lab/.venv-vast/bin/python
for bank in simclr byol imagenet50; do
    file="logs/$bank.id"
    if [[ ! -s "$file" ]]; then
        sbatch --parsable -p short --gres=gg:g0:1,vmem:8g -c 3 --mem=16G -t 03:30:00 --array='0-5%3' \
          --exclude='creek-[01-02],dumfries-[004-010],binky-[01-05],gringolet-[02-03],incitatus-02' \
          -J "ptm-$bank" -o "$PWD/logs/$bank-%A_%a.log" \
          --wrap="OPENBLAS_NUM_THREADS=2 OMP_NUM_THREADS=2 $python -u study.py $bank \$SLURM_ARRAY_TASK_ID" > "$file.tmp"
        mv "$file.tmp" "$file"
    fi
    cat "$file"
done
