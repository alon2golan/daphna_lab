#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
export SLURM_CONF=/vol/slurm/phoenix/slurm.conf PATH=/vol/slurm/phoenix/bindir/bin:$PATH
exec 9>submission.lock
flock -x 9
for bank in byol simclr imagenet50; do
    for task in graph heads; do
        record="$bank/$task.id"
        flags=()
        if [[ "$task" == graph ]]; then flags+=(--gres=gg:g0:1,vmem:8g); fi
        if [[ ! -s "$record" ]]; then
            sbatch --parsable -p short -c 4 --mem=16G -t 01:30:00 --job-name="asym-$task" \
                --exclude='creek-[01-02],dumfries-[004-010],binky-[01-05],gringolet-[02-03],incitatus-02' \
                "${flags[@]}" --output="$bank/$task-%j.log" \
                --wrap="OPENBLAS_NUM_THREADS=4 OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 /cs/labs/daphna/tomn/projects/daphna_lab/.venv-vast/bin/python -u controls.py $task $bank" > "$record"
        fi
        echo "$bank $task $(cat "$record")"
    done
done
