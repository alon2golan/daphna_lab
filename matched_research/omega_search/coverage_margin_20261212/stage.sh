#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
host=tomn@phoenix-gw.cs.huji.ac.il
dest=/cs/labs/daphna/tomn/projects/coverage_margin_20261212
gateway="ssh -o BatchMode=yes -o ConnectTimeout=10 -S /tmp/daphna-lab-ssh-$(id -u)/gateway.sock"
rsync -rt -e "$gateway" ../prototype_regret_20261212/run_regret.py ../prototype_regret_20261212/regret.py cover.py release.py release.sh job.sh tasks.txt PROTOCOL.md array.sh submit.sh "$host:$dest/"
$gateway "$host" "cd '$dest' && bash submit.sh"
