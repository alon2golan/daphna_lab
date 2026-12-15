#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
export SLURM_CONF=/vol/slurm/phoenix/slurm.conf PATH=/vol/slurm/phoenix/bindir/bin:$PATH
mkdir -p logs
name=$1
test -s "$name.txt"
test ! -s "$name.id"
n=$(wc -l < "$name.txt")
opts=(--gres=gg:g0:1,vmem:8g --mem=18G)
if [[ $name = published* ]]; then opts=(--gres=gpu:a5000:1 --mem=38G);fi
sbatch --parsable -p short -c 3 --array="${2:-0-$((n-1))%12}" --exclude='gringolet-02,creek-01,dumfries-[004-010],binky-[01-05]' \
  "${opts[@]}" -t 04:00:00 -J "cov-$name" -o "logs/$name-%A_%a.log" \
  --wrap="bash '$PWD/job.sh' $name.txt \$SLURM_ARRAY_TASK_ID" | tee "$name.id"
