#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
export SLURM_CONF=/vol/slurm/phoenix/slurm.conf PATH=/vol/slurm/phoenix/bindir/bin:$PATH
mkdir -p logs imagenet50 mpl
exec 9>logs/lock; flock -x 9
link_file() {
    test -s "$1"
    if [[ ! -e $2 ]]; then ln -s "$PWD/$1" "$2"; fi
    cmp "$1" "$2"
}
link_file ../graph_variance_weight_20261211/archive_native.csv archive_native.csv
for f in cold.npz certified.json evaluation_manifest.json;do
    link_file "../coverage_margin_20261212/imagenet50/$f" "imagenet50/$f"
done
if [[ ! -s launch.id ]];then
    sbatch --parsable -p short --nice=2430 --chdir=/tmp --gres=gpu:a10:1 -c 3 --mem=25G -t 01:35:00 \
        --array="0-3%2" -J "margin-draws" -o "$PWD/logs/screen-%A_%a.log" \
        --wrap="bash '$PWD/job.sh' \$SLURM_ARRAY_TASK_ID screen" >launch.id.pending
    mv launch.id.pending launch.id
fi
cat launch.id
