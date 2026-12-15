#!/bin/bash
set -euo pipefail
cd "$(dirname "$0")"
export PATH=/vol/slurm/phoenix/bindir/bin:$PATH SLURM_CONF=/vol/slurm/phoenix/slurm.conf
old=$PWD/../imagenet50_covsplit_20261208
test ! -e select.id
mkdir -p geometry early orders trajectories scores mpl_cache logs
ln -s "$old/inputs" inputs
ln -s "$old/geometry/cache" "$old/geometry/rbf.npy" geometry/
ln -s "$PWD/../radius_product_20261212/imagenet50/graph.npz" geometry/radius.npz
sha256sum -c <<EOF
9b097b2ef98637a242369de5f75087258dea9799a68fc48bf894bda085bd33fb  geometry/radius.npz
9f9aadcc4bad3338be8570129f73fcd0f6488072c34f87fd5106ac47040d3be8  $old/grid.py
de4d5920c82a18f7b512ca9cb7d68733b507b6f281f00ffa447888b924923354  ../cifar100_covsplit_20261208/split_rules.py
EOF
../daphna_lab/.venv-vast/bin/python -c 'import numpy as np; x=np.load("pc_r085.npz"); np.testing.assert_array_equal(np.load("inputs/eligible.npy")[x["local"]],x["rows"]);np.save("geometry/probcover_order.npy",x["local"])'
opts=(--parsable -p short --array=0-107 -c 3 --kill-on-invalid-dep=yes --exclude='gringolet-02,creek-01,dumfries-[004-010],binky-[01-05]')
sel=$(sbatch "${opts[@]}" --mem=26G -t 04:00:00 -J cov85-s -o 'logs/s-%A_%a.log' job.sh select)
echo "$sel" | tee select.id
fit=$(sbatch "${opts[@]}" --dependency="aftercorr:$sel" --gres=gg:g0:1,vmem:8g --mem=18G -t 04:00:00 -J cov85-f -o 'logs/f-%A_%a.log' job.sh fit)
echo "$fit" | tee fit.id
