#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
export SLURM_CONF=/vol/slurm/phoenix/slurm.conf PATH=/vol/slurm/phoenix/bindir/bin:$PATH
mkdir -p logs
exec 9>logs/submission.lock
flock -x 9
python=/cs/labs/daphna/tomn/projects/daphna_lab/.venv-vast/bin/python
for bank in byol simclr imagenet50; do
  file="logs/$bank.id"
  if [[ ! -s $file ]]; then
    sbatch --parsable -p short -c 4 --mem=18G -t 00:50:00 --gres=gg:g0:1,vmem:8g \
      --array=0-4%2 --chdir=/tmp --job-name="cs-scatter-$bank" --output="$PWD/logs/$bank-%A_%a.log" \
      --exclude='creek-[01-02],dumfries-[004-010],binky-[01-05],gringolet-[02-03],incitatus-02,wadi-04' \
      --wrap="OPENBLAS_NUM_THREADS=4 OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 $python -u $PWD/run.py $bank \$SLURM_ARRAY_TASK_ID" > "$file.pending"
    mv "$file.pending" "$file"
  fi
  echo "$bank $(cat "$file")"
done
