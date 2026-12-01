#!/bin/bash
#SBATCH --partition=short
#SBATCH --cpus-per-task=1
#SBATCH --mem=2G
#SBATCH --time=00:40:00
set -euo pipefail
projects=/cs/labs/daphna/tomn/projects
study=$projects/cifar100_grid_fill_20261201
python=$projects/daphna_lab/.venv-vast/bin/python
cd "$study"
stage=$(mktemp -d "$study/exports.XXXXXXXX")
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
"$python" export.py "$stage/accuracy.csv"
"$python" export.py --published "$stage/published.csv"
"$python" grid_status.py "$stage" --require-complete
for table in paired controls histories; do
    "$python" collect_npc.py --table "$table" > "$stage/$table.csv"
done
# Publish a complete snapshot in a single rename after both families validate.
ln -s "$stage" "$stage.link"
mv -Tf "$stage.link" "$study/verified_exports"
