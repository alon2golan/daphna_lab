#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
export SLURM_CONF=/vol/slurm/phoenix/slurm.conf PATH=/vol/slurm/phoenix/bindir/bin:$PATH
exec 9>submission.lock
flock -x 9
[[ ! -s array.id ]] || exit 0
for case in sym20 sym30 sym40 sym50; do
    for method in paired_margin point_conf; do
        test "$(wc -l < "../imagenet50/native/${case}_$method.csv")" -eq 5
        test -s "../imagenet50/evaluation/orders/$case/$method.npz"
    done
done
mkdir -p imagenet50/evaluation
[[ -e archive_native.csv ]] || ln -s ../archive_native.csv archive_native.csv
[[ -e imagenet50/evaluation_manifest.json ]] || ln -s ../../imagenet50/evaluation_manifest.json imagenet50/evaluation_manifest.json
[[ -e imagenet50/evaluation/orders ]] || ln -s ../../../imagenet50/evaluation/orders imagenet50/evaluation/orders
# Use the exact screen environment, changing only the Python entry point.
echo '630bca9df2b41efd44cc61aca313447ea134f969dfd12657f2d6c4c9773c9bef  ../job.sh' | sha256sum -c -
sed 's|"$r/study.py"|"$r/imagenet50_confirmation/fit.py"|' ../job.sh > task.sh
grep -q 'imagenet50_confirmation/fit.py' task.sh
sbatch --parsable -p short --chdir=/tmp --nice=850 --exclude=wadi-04 --array=0-7%2 \
    --gres=gpu:a10:1 -c 2 --mem=23G -t 03:00:00 -J point-confirm -o "$PWD/fit-%A_%a.log" \
    --wrap="bash '$PWD/task.sh' \$SLURM_ARRAY_TASK_ID" > array.id
cat array.id
