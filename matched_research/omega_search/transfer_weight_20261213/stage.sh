#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
host=tomn@phoenix-gw.cs.huji.ac.il
dest=/cs/labs/daphna/tomn/projects/transfer_weight_20261213
gateway="ssh -o BatchMode=yes -o ConnectTimeout=10 -S /tmp/daphna-lab-ssh-$(id -u)/gateway.sock"
group="${1:-extend}"
[[ "$group" =~ ^[a-z0-9_]+$ && -s "$group.txt" ]]
slots="${2:-3}"; [[ "$slots" =~ ^[1-4]$ ]]
rsync -rt -e "$gateway" ../prototype_regret_20261212/{run_regret,regret}.py ./*.py other_controls.csv ./*.txt ./*.md job.sh submit.sh "$host:$dest/"
$gateway "$host" "cd '$dest' && bash submit.sh '$group' '$slots'"
