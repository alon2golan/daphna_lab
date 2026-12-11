#!/bin/bash
set -euo pipefail
cd "$(dirname "$0")"
export SLURM_CONF=/vol/slurm/phoenix/slurm.conf PATH=/vol/slurm/phoenix/bindir/bin:$PATH
for c in clean sym20; do
 f=simclr/rounds/$c/0200
 [[ -f "$f/probe/training.jsonl" && ! -s "$f/probe/training.jsonl" && ! -e "$f/history.npz" && ! -e "$f/probe/best.pt" && ! -e "$f.pre_socket_fix" ]]
 mv "$f" "$f.pre_socket_fix"
done
opts=(--parsable -p short --kill-on-invalid-dep=yes --exclude='creek-[01-04],dumfries-[004-010],binky-[01-05],gringolet-02,incitatus-02' -c 3 -t 10:00:00 --gres=gg:g0:1,vmem:12g --mem=28G --array=0-1%2)
cases='set -- clean sym20; shift "$SLURM_ARRAY_TASK_ID";'
u=$(sbatch "${opts[@]}" -J sim-u-final -o sim-u-final-%A_%a.log --wrap="$cases bash job.sh acquire simclr \$1")
echo "$u"
sbatch "${opts[@]}" --dependency=aftercorr:$u -J sim-u-fit-final -o sim-u-fit-final-%A_%a.log --wrap="$cases bash job.sh fit simclr \$1 released_uherding"
