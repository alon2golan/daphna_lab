#!/bin/bash
set -euo pipefail
cd "$(dirname "$0")"
export SLURM_CONF=/vol/slurm/phoenix/slurm.conf PATH=/vol/slurm/phoenix/bindir/bin:$PATH
opts=(--parsable -p short --kill-on-invalid-dep=yes --exclude='creek-[01-04],dumfries-[004-010],binky-[01-05],gringolet-02,incitatus-02' -c 3 -t 10:00:00 --gres=gg:g0:1,vmem:12g --mem=28G)
cases='set -- clean sym20 sym30 sym40 sym50 cifar100n; shift "$SLURM_ARRAY_TASK_ID";'
for b in byol simclr; do
 j=32910009; [[ $b != simclr ]] || j=32910010
 for i in 0 1 2; do scancel "${j}_$i"; done
 sbatch "${opts[@]}" --array=0-2%3 --dependency=afterany:${j}_0:${j}_1:${j}_2 -J "$b-pc-r" -o "$b-pc-r-%A_%a.log" --wrap="$cases bash job.sh fit $b \$1 pc_calibrated"
done
scancel 32910012_0 32910012_1
u=$(sbatch "${opts[@]}" --dependency=afterany:32910012_0:32910012_1 --array=0-1%2 -J sim-u-r -o sim-u-r-%A_%a.log --wrap="$cases bash job.sh acquire simclr \$1")
echo "sim-u-r=$u"
sbatch "${opts[@]}" --dependency=aftercorr:$u --array=0-1%2 -J sim-u-fit-r -o sim-u-fit-r-%A_%a.log --wrap="$cases bash job.sh fit simclr \$1 released_uherding"
