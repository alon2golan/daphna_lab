#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
export SLURM_CONF=/vol/slurm/phoenix/slurm.conf PATH=/vol/slurm/phoenix/bindir/bin:$PATH
exec 9>submission.lock
flock -x 9
for bank in byol simclr imagenet50; do
    mkdir -p "$bank"
    idfile="$bank/job.id"
    if [[ -s "$idfile" && ${1:-} == --published-start ]]; then
        previous=$(cat "$idfile")
        if [[ $previous == 32913989 || $previous == 32913990 || $previous == 32913991 ]]; then
            state=$(sacct -X -n -P -j "$previous" --format=State | head -1)
            case "$state" in FAILED|COMPLETED|OUT_OF_MEMORY|NODE_FAIL) mv -n "$idfile" "$bank/unpublished-job-$previous.id";; *) exit 1;; esac
        fi
    fi
    if [[ -s "$idfile" && ${1:-} == --retry-failed ]]; then
        old=$(cat "$idfile"); state=$(sacct -X -n -P -j "$old" --format=State | head -1)
        if [[ $state == FAILED || $state == OUT_OF_MEMORY || $state == NODE_FAIL ]]; then mv -n "$idfile" "$bank/job-$old.id"; fi
    fi
    if [[ ! -s "$idfile" ]]; then
        sbatch --parsable -p short -c 4 --mem=8G -t 02:00:00 --gres=gg:g0:1,vmem:6g \
            --exclude='creek-[01-02],dumfries-[004-010],binky-[01-05],gringolet-[02-03],incitatus-02' \
            --job-name=poisson-mass --output="$PWD/$bank/log-%j.txt" \
            --wrap="OPENBLAS_NUM_THREADS=3 OMP_NUM_THREADS=4 /cs/labs/daphna/tomn/projects/daphna_lab/.venv-vast/bin/python -u $PWD/study.py $bank maxherding" > "$idfile"
    fi
    cat "$idfile"
done
