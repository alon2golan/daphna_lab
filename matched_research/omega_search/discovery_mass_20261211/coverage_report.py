"""Diagnose class discovery on frozen orders using true classes after selection."""
from pathlib import Path
import csv
import numpy as np
ROOT=Path(__file__).resolve().parent
DATA=Path('/private/tmp/gv-full-simclr-20261211')
rows=np.load(DATA/'eligible_rows.npy')
clean=np.load(DATA/'train_targets.npy')[rows]
base=np.load(DATA/'orders/maxherding.npy')
records=[]
for path in sorted((ROOT/'orders').glob('*.npy')):
    case=path.stem
    draw=0 if case in ('clean','cifar100n') else 2026121203
    observed=np.load(DATA/f'observed_{case}_{draw}.npy')[rows]
    for method,order in [('discovery_mass',np.load(path)),('maxherding',base)]:
        for b in range(100,1401,100):
            ids=order[:b]
            previous_classes=np.unique(clean[ids[:-100]])
            classes=np.unique(clean[ids])
            records.append(dict(condition=case,budget=b,method=method,true_classes=len(classes),
                                new_true_classes=len(classes)-len(previous_classes),
                                observed_classes=len(np.unique(observed[ids]))))
with (ROOT/'coverage_complete.csv').open('w') as f:
    writer=csv.DictWriter(f,records[0],lineterminator='\n')
    writer.writeheader()
    writer.writerows(records)
