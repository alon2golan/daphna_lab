#!/usr/bin/env bash
set -eu -o pipefail
here=$(cd "$(dirname "$0")" && pwd)
socket="/tmp/daphna-lab-ssh-$(id -u)/gateway.sock"
host=tomn@phoenix-gw.cs.huji.ac.il
dest=/cs/labs/daphna/tomn/projects/covherding_residual_metric_20261211
transport="ssh -S $socket -o BatchMode=yes"
ssh -S "$socket" -o BatchMode=yes "$host" "mkdir -p '$dest'"
rsync -a -e "$transport" "$here/pilot.py" "$here/job.sh" "$here/submit.sh" "$here/PROTOCOL.md" "$here/advance.sh" "$here/follow.sh" "$here/report.py" "$host:$dest/"
rsync -a -e "$transport" "$here/../../local_evidence/geometry.py" "$host:$dest/metric_local.py"
rsync -a -e "$transport" "$here/../consensus_probcover_20261211/pilot.py" "$host:$dest/pilot_common.py"
tmpdir=$(mktemp -d)
for bank in byol simclr imagenet50; do
    mkdir "$tmpdir/$bank"
    python3 "$here/report.py" "$bank" --stage-controls "$tmpdir/$bank/controls.csv"
done
rsync -a -e "$transport" "$tmpdir/" "$host:$dest/"
ssh -S "$socket" -o BatchMode=yes "$host" "cd '$dest' && bash submit.sh && bash follow.sh"
