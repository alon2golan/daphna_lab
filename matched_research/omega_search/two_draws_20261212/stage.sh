#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
host=tomn@phoenix-gw.cs.huji.ac.il
dest=/cs/labs/daphna/tomn/projects/two_draws_20261212
gateway="ssh -o BatchMode=yes -o ConnectTimeout=10 -S /tmp/daphna-lab-ssh-$(id -u)/gateway.sock"
rsync -rt -e "$gateway" ../prototype_regret_20261212/{run_regret,regret}.py two.py job.sh PROTOCOL.md submit.sh "$host:$dest/"
$gateway "$host" "cd '$dest' && bash submit.sh"
