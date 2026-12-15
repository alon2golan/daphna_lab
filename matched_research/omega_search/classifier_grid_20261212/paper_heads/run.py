"""Replay the exact acquisition histories in the Local and Global Neighbours tab."""
from pathlib import Path
import sys
import time

import numpy as np
import pandas as pd
from heads import Task, classify, unit

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
from core import LIB, labeled, local, metadata, membership, validated
from fetch import P
from npc.npc_data import cells

UI = LIB.parents[1] / "vast_herding_dashboard_20261120"
KEY = ["method", "budget", "condition"]
COLS = ["bank", "method", "condition", "budget", "seed", "draw", "radius",
        "membership_key", "annotation_sha256", "fitted_count", "test_count", "local", "global"]


def archived(bank):
    df = pd.read_csv(UI / 'classifier_scores.csv')
    pc = 'pc_tuned' if bank == 'imagenet50' else 'probcover'
    rows = df[(df.bank == bank) & df.method.isin([pc, 'maxherding', 'uherding', 'npc'])].copy()
    if bank == 'imagenet50':
        rows['method'] = rows.method.replace({'pc_tuned':'probcover'})
        rows = pd.concat([rows, pd.read_csv(UI / 'classifier_imagenet50_extension.csv')])
    assert rows[rows.method=='probcover'].radius.eq(.85 if bank=='imagenet50' else .65).all()
    assert rows.seed.eq(0).all() and rows.draw.eq(0).all()
    assert len(rows) == (715 if bank=='imagenet50' else 800)
    assert not rows.duplicated(KEY).any()
    return rows[COLS].set_index(KEY, drop=False)


def selections(bank, method, eligible, annotations, raw):
    cases = {}
    for case, obs in annotations.items():
        if method == 'npc':
            for row, ids, idx, observed in cells(bank, case):
                np.testing.assert_array_equal(eligible[ids], idx)
                np.testing.assert_array_equal(obs[ids], observed)
                cases[int(row['budget']), case] = ids
        else:
            if method == 'probcover' and bank == 'imagenet50':
                with np.load(local(P / 'cov085_20261215/orders/clean/probcover.npz')) as order:
                    ids = order['local']
                    np.testing.assert_array_equal(eligible[ids], order['rows'])
            else:
                ids = labeled(bank, method, case, eligible, obs)
            assert len(set(ids)) == 2000
            for b in range(100, 2001, 100):
                cases[b, case] = ids[:b]
    assert len(cases) == (raw.method==method).sum()
    return cases


def run(bank, methods):
    start = time.monotonic()
    train, _, graph, eligible, annotations, test, truth = validated(bank)
    del graph
    fields = metadata(bank)['annotations']
    raw = archived(bank)
    mu = train.mean(axis=0, dtype=np.float64)
    query = test.astype(np.float64)
    simple_query = unit(query - mu)
    for method in methods:
        cases = selections(bank, method, eligible, annotations, raw)
        rows = []
        last = None
        for (b, case), ids in sorted(cases.items()):
            src = raw.loc[(method,b,case)]
            y = annotations[case][ids]
            assert src.fitted_count == len(ids) and src.test_count == len(truth)
            assert src.membership_key == membership(eligible[ids], y)
            assert src.annotation_sha256 == fields[case][1]
            if not np.array_equal(last, ids):
                task = Task(train[ids], query)
                simple = unit(task.x - mu)
                last = ids
            preds = classify(task, y, query, simple, simple_query)
            rows.append(dict(**src.to_dict(), **{k:100*np.mean(v==truth) for k,v in preds.items()}))
            if len(rows)%20 == 0:
                print(bank, method, b, len(rows), round(time.monotonic()-start,1), flush=True)
        path = HERE / f'{bank}_{method}.csv'
        pd.DataFrame(rows).to_csv(path.with_suffix('.tmp'), index=False, float_format='%.6f')
        path.with_suffix('.tmp').replace(path)
        print('DONE', path.name, len(rows), round(time.monotonic()-start,1), flush=True)


if __name__ == '__main__':
    run(sys.argv[1], sys.argv[2:] or ['maxherding','probcover','uherding','npc'])
