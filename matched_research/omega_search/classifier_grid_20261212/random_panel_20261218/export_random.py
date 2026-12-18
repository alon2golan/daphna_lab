"""Export completed measurements only, including fit metadata for identity checks."""
import csv
import gzip
import json
from pathlib import Path
import sys

root=Path(__file__).resolve().parent/'scores'
panels=[]
for path in sorted((root/'panel').glob('*/*.csv')):
    with path.open() as f:
        rows=list(csv.DictReader(f))
    assert len(rows)==36
    panels.extend(rows)
records={'panel':panels}
for kind in ('itai','mlp','supervised'):
    records[kind]=[json.loads(f.read_text()) for f in sorted((root/kind).glob('*/*.json'))]
sys.stdout.buffer.write(gzip.compress(json.dumps(records,allow_nan=False).encode(),compresslevel=2))
