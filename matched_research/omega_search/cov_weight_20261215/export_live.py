"""Read verified Phoenix MLP checkpoints. This exporter never launches or changes jobs."""
import csv
import gzip
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parent
KEYS = ('bank', 'method', 'condition', 'budget', 'seed', 'annotation_sha256', 'membership_key')


def snapshot():
    out=[]
    for path in sorted(ROOT.glob('*/native/*.csv')):
        paired=path.parent.parent/'nearest'/path.name
        if not paired.is_file():
            continue
        with paired.open() as f:
            fingerprint={tuple(row[k] for k in KEYS):row for row in csv.DictReader(f)}
        if len(fingerprint)!=20:
            raise ValueError('Incomplete order')
        with path.open() as f:
            for row in csv.DictReader(f):
                key=tuple(row[k] for k in KEYS)
                assert key in fingerprint and row['seed']=='0'
                assert int(row['test_count'])==(2500 if row['bank']=='imagenet50' else 10000)
                out.append({**dict(zip(KEYS,key)), 'one_nn':float(fingerprint[key]['one_nn']),
                            'mlp':float(row['mlp'])})
    return out


if __name__=='__main__':
    sys.stdout.buffer.write(gzip.compress(json.dumps(snapshot(),allow_nan=False).encode()))
