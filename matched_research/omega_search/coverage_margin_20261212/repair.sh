#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
host=tomn@phoenix-gw.cs.huji.ac.il
dest=/cs/labs/daphna/tomn/projects/coverage_margin_20261212
gateway="ssh -o BatchMode=yes -o ConnectTimeout=10 -S /tmp/daphna-lab-ssh-$(id -u)/gateway.sock"
rsync -rt -e "$gateway" release.py recheck_release.sh "$host:$dest/"
$gateway "$host" "cd '$dest' && bash recheck_release.sh"
