#!/bin/bash
set -euo pipefail
cd "$(dirname "$0")"
arm=$1
case "$arm" in
    npc|weighted_npc) ;;
    *) exit 2 ;;
esac
root=/private/tmp/local-bank-recovery-20261212
py=/private/tmp/gv-local-simclr-20261211/venv/bin/python
export OPENBLAS_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
export MPLCONFIGDIR=$root/mpl-cache PYTHONPATH=$root/native_tools
for condition in clean sym20 sym30 sym40 sym50 cifar100n asym20 asym30 asym40 asym50; do
    output=$root/byol/published_npc/cpu/$condition/$arm
    if [[ ! -s "$output/scores.json" ]]; then
        "$py" -u npc_release.py "$arm" "$condition" --device cpu > "$root/byol/npc_$arm-$condition.log" 2>&1
    fi
done
