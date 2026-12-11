#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
index=$1
completed=$(python3 - "$index" <<'PY'
import csv,sys
from pathlib import Path
tasks=[(draw,bank,case,method) for draw in (2026121201,2026121202)
    for case in ('sym20','sym30','sym40','sym50') for bank in ('byol','simclr','imagenet50')
    for method in ('maxherding','probcover','pc_calibrated') if (bank,method)!=('imagenet50','pc_calibrated')]
d,b,c,m=tasks[int(sys.argv[1])]
p=Path(str(d))/b/'native'/f'{c}_{m}.csv'
if p.is_file():
    with p.open() as f: rows=list(csv.DictReader(f))
    assert [int(r['budget']) for r in rows]==[200,400,800,1400] and all((r['bank'],r['condition'],r['method'])==(b,c,m) for r in rows)
print(int(p.exists()))
PY
)
if [[ $completed == 0 ]]; then exec bash job.sh fit "$index"; fi
