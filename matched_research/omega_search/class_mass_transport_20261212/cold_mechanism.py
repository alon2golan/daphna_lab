"""After the local orders are frozen, score the initial calibrated probabilities on untouched training rows."""
import json
from pathlib import Path
import sys
import tempfile

import numpy as np
import pandas as pd

from mass_projection import ARMS,project

HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parent/'prototype_jackknife_20261212'))
from orders import DATA,checked_inputs


def run():
    rows,cases=checked_inputs()
    truth=cases['clean'][2]
    first=np.load(DATA/'orders/maxherding.npy')[:100]
    rest=np.ones(len(rows),bool);rest[first]=False
    cache=Path(tempfile.gettempdir())/'class-mass-transport-local-20261212'
    out=[]
    for case,(_,digest,observed) in cases.items():
        for arm in ARMS:
            orderpath=HERE/'fresh_simclr/orders'/f'{case}_{arm}.npz'
            if not orderpath.is_file():continue
            with np.load(orderpath) as f:order=f['local']
            if len(order)!=1400:continue
            inputs=list(cache.glob(case+'_*.npy'))
            assert len(inputs)==1
            p=np.load(inputs[0],mmap_mode='r');q,diag=project(p,arm)
            before,after=p.argmax(1),q.argmax(1)
            seen=np.isin(np.arange(p.shape[1]),np.unique(observed[first]))
            changed=rest&(before!=after)
            ratio=(q.max(1)-np.partition(q,-2,axis=1)[:,-2])
            rawmargin=(p.max(1)-np.partition(p,-2,axis=1)[:,-2])
            picked=order[100:200]
            out.append(dict(condition=case,arm=arm,annotation_sha256=digest,unlabeled_rows=int(rest.sum()),
                seen_labels=int(seen.sum()),unseen_prior=float(1-seen.mean()),raw_mass_unseen=float(p[rest][:,~seen].sum(1).mean()),
                adjusted_mass_unseen=float(q[rest][:,~seen].sum(1).mean()),raw_accuracy=float(100*np.mean(before[rest]==truth[rest])),
                adjusted_accuracy=float(100*np.mean(after[rest]==truth[rest])),changed_top=int(changed.sum()),
                corrected=int(np.sum(changed&(after==truth))),spoiled=int(np.sum(changed&(before==truth))),
                new_winner_unseen=int(np.sum(changed&~seen[after])),old_winner_unseen=int(np.sum(changed&~seen[before])),
                chosen_new_true_classes=int(len(set(truth[picked])-set(truth[first]))),
                mean_weight_increase_on_original_error=float(np.mean((rawmargin-ratio)[rest&(before!=truth)])),
                mean_weight_increase_on_original_correct=float(np.mean((rawmargin-ratio)[rest&(before==truth)]))))
    if len(out)==20:
        dest=HERE/'fresh_simclr/cold_mechanism.csv'
        pd.DataFrame(out).to_csv(dest,index=False,float_format='%.6f')
        print(pd.DataFrame(out).query("condition=='clean'")[['arm','seen_labels','unseen_prior','raw_mass_unseen','raw_accuracy','adjusted_accuracy','changed_top','corrected','spoiled','new_winner_unseen']].to_string(index=False))
    return len(out)


if __name__=='__main__':print(run())
