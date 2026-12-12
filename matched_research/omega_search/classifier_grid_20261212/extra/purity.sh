#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
export SLURM_CONF=/vol/slurm/phoenix/slurm.conf PATH=/vol/slurm/phoenix/bindir/bin:$PATH
exec 9>submission.lock
flock -x 9
p=/cs/labs/daphna/tomn/projects
python=$p/daphna_lab/.venv-vast/bin/python
paths=$p/cifar100_herding_20261119/source:$p/vast_followup_20261024/runtime_deps:$p/vast_expanded_20261019/runtime_deps
for b in barlow moco; do
    args=(--parsable -p short --chdir=/tmp --nice=100 --exclude=wadi-04 -c 6 --mem=16G -t 02:00:00)
    if [[ ! -s "$b/calibration.id" ]]; then
        sbatch "${args[@]}" -J "purity-$b" -o "$PWD/$b/purity-%j.log" \
            --wrap="env OMP_NUM_THREADS=6 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1 PYTHONPATH='$paths' '$python' -u '$PWD/calibrate.py' '$b'" > "$b/calibration.id"
    fi
    if [[ ! -s "$b/calibrated-readouts.id" ]]; then
        sbatch "${args[@]}" --dependency="afterok:$(cat "$b/calibration.id"):$(cat "$b/readouts.id")" \
            --kill-on-invalid-dep=yes -J "pc-heads-$b" -o "$PWD/$b/pc-heads-%j.log" \
            --wrap="env OMP_NUM_THREADS=6 OPENBLAS_NUM_THREADS=6 MKL_NUM_THREADS=6 PYTHONDONTWRITEBYTECODE=1 '$python' -u '$PWD/readouts.py' '$b' --calibrated" > "$b/calibrated-readouts.id"
    fi
    echo "$b $(cat "$b/calibration.id") $(cat "$b/calibrated-readouts.id")"
done
