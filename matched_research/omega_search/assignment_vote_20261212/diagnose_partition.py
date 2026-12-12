"""Post-acquisition diagnostics: compare fixed clusters to clean train classes, never score test data."""
import csv
import json
from pathlib import Path
import sys

import numpy as np
from scipy.optimize import linear_sum_assignment
from scipy.stats import spearmanr

from assignment import ARMS, CASES, profiles

HERE=Path(__file__).resolve().parent
P=HERE.parent


def run(bank):
    out=HERE/bank
    if bank=='fresh_simclr':
        sys.path.insert(0,str(P/'prototype_jackknife_20261212'))
        from orders import checked_inputs
        eligible,cases=checked_inputs()
        clean=cases['clean'][2]
    else:
        sys.path.insert(0,str(P/'prototype_maxherding_20261211'))
        from maxhead import t
        t.CASES=CASES
        _,_,_,eligible,_,observed,_=t.archive(bank)
        clean=observed['clean']
    with np.load(out/'partition.npz') as z:
        groups=z['groups'].astype(int)
        np.testing.assert_array_equal(eligible,z['eligible'])
    count=50 if bank=='imagenet50' else 100
    # Only read hidden labels after every trajectory whose diagnostic is reported is fixed.
    file=lambda c,m:(out/'orders'/f'{c}_{m}.npz' if bank=='fresh_simclr' else out/'evaluation/orders'/c/f'{m}.npz')
    assert all(file(c,m).is_file() for c in (CASES[:-1] if bank=='imagenet50' else CASES) for m in ARMS)
    hist=np.bincount(groups*count+clean,minlength=count**2).reshape(count,count)
    r,c=linear_sum_assignment(hist,maximize=True)
    pure=hist.max(1);sizes=hist.sum(1)
    audit=dict(bank=bank,eligible=len(clean),classes=count,distinct_modal_classes=len(np.unique(hist.argmax(1))),
          best_bijection_purity=float(hist[r,c].sum()/len(clean)),independent_row_purity=float(pure.sum()/len(clean)),
          cluster_purity_quantiles=np.percentile(pure/sizes,[0,25,50,75,100]).tolist(),
          posthoc_only=True,readout_source='ordinary clean training classes, excluded from every acquisition calculation')
    (out/'posthoc_partition.json').write_text(json.dumps(audit,indent=2)+'\n')
    rows=[]
    for arm in ARMS:
        with np.load(file('clean',arm)) as z:
            order=z['local'];np.testing.assert_array_equal(z['known'],clean[order])
        for b in [100,400,800,1300]:
            train=order[:b];picked=order[b:b+100]
            mask=np.ones(len(clean),bool);mask[train]=False
            held_groups=groups[mask]
            held=np.bincount(held_groups*count+clean[mask],minlength=count**2).reshape(count,count)
            rem=held.sum(1);risk=1-np.divide(held.max(1),rem,out=np.zeros(count),where=rem>0)
            weights,_,profile=profiles(groups,train,clean[train],count,arm)
            marginal=weights[mask]
            rank=float(spearmanr(marginal,risk[held_groups]).statistic) if marginal.max()>marginal.min() else None
            rows.append(dict(bank=bank,method=arm,previous_budget=b,targets=len(held_groups),weighted_rank_correlation_with_class_impurity=rank,
                 mean_next_batch_cluster_impurity=risk[groups[picked]].mean(),mean_all_unlabeled_cluster_impurity=risk[held_groups].mean(),
                 mean_next_batch_cluster_size=sizes[groups[picked]].mean(),mean_all_unlabeled_cluster_size=sizes[held_groups].mean()))
    dest=out/'posthoc_rank.csv'
    with dest.open('w',newline='') as f:
        writer=csv.DictWriter(f,fieldnames=list(rows[0]),lineterminator='\n');writer.writeheader();writer.writerows(rows)
    print(bank,audit['best_bijection_purity'],audit['independent_row_purity'],flush=True)


if __name__=='__main__':run(sys.argv[1])
