"""Uniform sampling of eligible CIFAR-100 BYOL rows, independent of labels/features."""
from pathlib import Path
import sys

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
from core import BUDGETS, frozen, membership, metadata, transforms, validated

SEED = 0
BANK = 'byol'


def prepare():
    # Validate the complete CIFAR-100N alignment before slicing. The dashboard
    # request is scoped to clean CIFAR-100 BYOL.
    train, _, graph, eligible, annotations, test, truth = validated(BANK)
    del graph
    assert len(eligible) == 45000 and len(truth) == 10000
    ids = np.random.default_rng(SEED).permutation(len(eligible))[:max(BUDGETS)]
    assert len(np.unique(ids)) == 2000
    case = 'clean'
    known = annotations[case][ids]
    pin = metadata(BANK)['annotations'][case][1]
    rows = []
    for b in BUDGETS:
        rows.append(dict(bank=BANK,method='random',condition=case,budget=b,seed=SEED,draw=0,
                         membership_key=membership(eligible[ids[:b]],known[:b]),
                         annotation_sha256=pin,fitted_count=b,test_count=len(truth)))
    ops = frozen()
    maps = transforms(train,test,BANK,ops)
    query = ops['unit'](test)
    raw = ops['unit'](train[ids])
    # Only labeled rows vote, with the first selected row breaking exact ties.
    sims = query @ raw.T
    for row in rows:
        b = row['budget']
        y = known[:b]
        row['one_nn'] = 100*np.mean(y[sims[:,:b].argmax(axis=1)] == truth)
        for key, pair in maps.items():
            row[key] = 100*np.mean(ops['predict'](*pair,ids[:b],y)==truth)
        row['classes_seen'] = len(np.unique(y))
    scores = pd.DataFrame(rows)
    ui = HERE.parents[3]/'vast_herding_dashboard_20261120'
    scores.to_csv(ui/'classifier_random_byol.csv',index=False,float_format='%.6f')
    print(scores[['budget','classes_seen','local','global','one_nn']].to_string(index=False))


if __name__ == '__main__':
    prepare()
