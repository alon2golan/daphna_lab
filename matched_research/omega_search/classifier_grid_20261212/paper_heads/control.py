"""Isolate the covariance step and independently replay Local on every matched set."""
import numpy as np
import pandas as pd
from run import HERE, archived, selections, membership, validated
from core import frozen, transforms


def check(bank):
    train, _, graph, eligible, annotations, test, truth = validated(bank)
    del graph
    raw = archived(bank)
    ops = frozen()
    local = transforms(train, test, bank, ops)['local']
    z, q = ops['unit'](train), ops['unit'](test)
    center = z.mean(axis=0, dtype=np.float64)
    plain = tuple(ops['unit'](x-center).astype(np.float32) for x in (z, q))
    rows = []
    for method in ('maxherding', 'probcover', 'uherding', 'npc'):
        for (budget, case), ids in selections(bank, method, eligible, annotations, raw).items():
            r = raw.loc[method, budget, case]
            y = annotations[case][ids]
            assert r.membership_key == membership(eligible[ids], y)
            def score(features):
                return np.mean(ops['predict'](*features, ids, y)==truth)*100
            rows.append(dict(bank=bank, method=method, budget=budget, condition=case,
                             membership_key=r.membership_key, cosine=score(plain),
                             replay_difference=round(score(local)-r.local, 6)))
        print(bank,method,len(rows),flush=True)
    df=pd.DataFrame(rows)
    print(bank,df.replay_difference.value_counts(),flush=True)
    df.to_csv(HERE / f'{bank}_control.csv', index=False, float_format='%.6f')


if __name__ == '__main__':
    for b in ('byol','simclr','imagenet50'):
        check(b)
