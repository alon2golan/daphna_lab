#!/bin/bash
set -euo pipefail
cd "$(dirname "$0")"
export SLURM_CONF=/vol/slurm/phoenix/slurm.conf PATH=/vol/slurm/phoenix/bindir/bin:$PATH
o=(--parsable -p short --kill-on-invalid-dep=yes --exclude='creek-[01-02],dumfries-[004-010],binky-[01-05],gringolet-02,incitatus-02')
run() { sbatch "${o[@]}" "$@"; }
gpu=(--gres=gg:g0:1,vmem:8g)
s=$(run --mem=6G -c 2 -t 01:00:00 -J tiny-split -o split-%j.log --wrap='bash job.sh split')
raw=$(run --dependency="afterok:$s" "${gpu[@]}" --mem=52G -c 5 -t 12:00:00 -J tiny-raw -o raw-%j.log --wrap='bash job.sh raw')
cons=$(run --dependency="afterok:$raw" "${gpu[@]}" --mem=52G -c 5 -t 12:00:00 -J tiny-cons -o cons-%j.log --wrap='bash job.sh consensus')
pc=$(run --dependency="afterok:$s" "${gpu[@]}" --mem=28G -c 5 -t 08:00:00 -J tiny-pc -o pc-%j.log --wrap='bash job.sh pc')
ty=$(run --dependency="afterok:$s" --mem=22G -c 4 -t 12:00:00 -J tiny-ty -o typi-%j.log --wrap='bash job.sh typiclust')
u=$(run --dependency="afterok:$raw" "${gpu[@]}" --array=0-4%2 --mem=22G -c 3 -t 06:00:00 -J tiny-u -o u-%A_%a.log --wrap='bash job.sh uherding "$SLURM_ARRAY_TASK_ID"')
g=$(run --dependency="afterok:$cons:$pc:$ty" --mem=12G -c 4 -t 02:00:00 -J tiny-geo1nn -o geomscore-%j.log --wrap='bash job.sh score geometry')
f=$(run --dependency="afterok:$cons:$pc:$ty:$u" --mem=12G -c 4 -t 02:00:00 -J tiny-full1nn -o fullscore-%j.log --wrap='bash job.sh score full')
echo "split=$s raw=$raw consensus=$cons pc=$pc typiclust=$ty uherding=$u geometric_readout=$g full_readout=$f"
