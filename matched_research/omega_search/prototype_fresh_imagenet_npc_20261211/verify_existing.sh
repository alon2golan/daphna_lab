#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
if [[ $# -eq 0 || ${1:-} == all || ${1:-} == '{0..15}' ]]; then set -- {0..15}; fi
for index in "$@"; do
    completed=$(python3 - "$index" <<'PY'
import sys
from pathlib import Path
tasks=[(d,c,m) for c in ("sym20","sym30","sym40","sym50") for d in (2026121201,2026121202) for m in ("npc","weighted_npc")]
d,c,m=tasks[int(sys.argv[1])]
print(int((Path(str(d))/"npc_reference"/c/m/"summary.json").is_file()))
PY
)
    if [[ "$completed" == 1 ]]; then bash job.sh "$index"; fi
done
