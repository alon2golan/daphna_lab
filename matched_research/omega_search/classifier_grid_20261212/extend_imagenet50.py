"""Extend both prototype classifiers on the saved ImageNet50 0.85 ProbCover labels."""
import numpy as np
import pandas as pd

from core import LIB, frozen, transforms
from bank import local, membership, metadata, validated
from fetch import P

UI = LIB.parents[1] / 'vast_herding_dashboard_20261120'
BANK = 'imagenet50'


def main():
    train, _, _, eligible, annotations, test, truth = validated(BANK)
    ops = frozen()
    maps = transforms(train, test, BANK, ops)
    with np.load(local(P / 'cov085_20261215/orders/clean/probcover.npz')) as order:
        ids = order['local']
        np.testing.assert_array_equal(eligible[ids], order['rows'])
    assert len(ids) == len(set(ids)) == 2000
    five = pd.read_csv(LIB / 'five_nn_20261215/imagenet50.csv').query('method=="probcover"')
    saved = pd.read_csv(UI / 'classifier_scores.csv').query('bank=="imagenet50" and method=="pc_tuned"')
    assert len(five)==180 and len(saved)==126 and five.radius.eq(.85).all() and saved.radius.eq(.85).all()
    older = saved.set_index(['condition', 'budget'])
    fields = metadata(BANK)['annotations']
    rows = []
    for r in five.itertuples():
        chosen = ids[:r.budget]
        y = annotations[r.condition][chosen]
        assert r.membership_key == membership(eligible[chosen], y)
        assert r.annotation_sha256 == fields[r.condition][1]
        scores = {name: 100*np.mean(ops['predict'](*pair,chosen,y)==truth) for name,pair in maps.items()}
        if r.budget <= 1400:
            prior = older.loc[(r.condition, r.budget)]
            assert prior.membership_key==r.membership_key and prior.annotation_sha256==r.annotation_sha256
            np.testing.assert_allclose([prior.local, prior['global'], prior.one_nn, prior.five_nn],
                                       [scores['local'], scores['global'], r.one_nn, r.five_nn], atol=1e-5, rtol=0)
        else:
            rows.append(dict(bank=BANK,method='probcover',condition=r.condition,budget=r.budget,seed=0,draw=0,
                             membership_key=r.membership_key,annotation_sha256=r.annotation_sha256,
                             test_count=len(truth),fitted_count=r.budget,radius=.85,
                             **scores,one_nn=r.one_nn,five_nn=r.five_nn))
    assert len(rows) == 54
    pd.DataFrame(rows).to_csv(UI/'classifier_imagenet50_extension.csv',index=False,float_format='%.6f')
    print('Reproduced 126 earlier comparisons and added 54 budgets at radius 0.85.')


if __name__ == '__main__':
    main()
