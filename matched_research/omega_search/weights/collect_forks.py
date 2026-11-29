"""Export paired one-batch effects relative to the official next 100 MaxHerding purchases."""
import argparse
import csv
import hashlib
import json
from pathlib import Path

import numpy as np


def collect(source, output):
    rows = []
    for f in sorted(source.glob('*/*.json')):
        record = json.loads(f.read_text())
        ref = json.loads((f.parent / f"maxherding_{record['prefix']}.json").read_text())
        for key in ('condition', 'budget', 'prefix', 'test_count'):
            if record[key] != ref[key]:
                raise ValueError(f'Unpaired {f.name}')
        new = np.array(record['new_rows'], dtype='<i8')
        if len(np.unique(new)) != 100 or record['budget'] != record['prefix'] + 100:
            raise ValueError(f'Invalid purchases in {f.name}')
        rows.append((record['condition'],record['prefix'],record['budget'],record['method'],record['test_count'],
                     record['one_nn_percent'],ref['one_nn_percent'],record['one_nn_percent']-ref['one_nn_percent'],
                     hashlib.sha256(new.tobytes()).hexdigest()))
    with output.open('w', newline='') as out:
        write = csv.writer(out, lineterminator='\n')
        write.writerow(('condition','prefix','budget','method','test_count','one_nn_percent','reference_percent',
                        'difference_pp','order_sha256'))
        write.writerows(sorted(rows))
    print(len(rows), 'of 96 rows')


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('source', type=Path)
    p.add_argument('output', type=Path)
    args = p.parse_args()
    collect(args.source, args.output)
