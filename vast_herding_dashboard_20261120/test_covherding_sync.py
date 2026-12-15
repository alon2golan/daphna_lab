"""Verify that partial job results cannot silently change a measured curve."""
from pathlib import Path
import sys
from tempfile import TemporaryDirectory

import pandas as pd
import numpy as np

HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parent))
from vast_herding_dashboard_20261120 import covherding_sync as sync
from vast_herding_dashboard_20261120 import coverherding_ablation as app


def bad(rows,previous=None):
    try:
        sync.validate(rows,previous)
    except (ValueError,AssertionError):
        return
    raise AssertionError("Accepted a mismatched snapshot")


def test():
    measured=pd.read_csv(sync.ROOT/'accuracy.csv')
    parent=pd.read_csv(sync.ROOT/'archive_native.csv')
    start=measured[(measured.bank=='byol') & (measured.method=='pc_every_vote') &
                   (measured.budget==100) & measured.condition.eq('clean')].copy()
    row=parent[parent.membership_key.eq(start.membership_key.iloc[0])].iloc[0]
    start['mlp']=row.mlp
    one=sync.validate(start)
    bad(pd.concat([one,one]))
    bad(one.assign(annotation_sha256="0"*64))
    bad(one.assign(membership_key="0"*64))
    bad(one.assign(mlp=-1))
    bad(one.assign(mlp=32.),one)
    bad(one.assign(one_nn=99.))
    release=parent[parent.method.eq('released_uherding')].iloc[:8]
    bad(release.assign(membership_key='0'*64))
    both=sync.validate(pd.concat([start,release]),one)
    bad(one,both)
    with TemporaryDirectory() as tmp:
        snap=sync.SNAPSHOT
        sync.SNAPSHOT=Path(tmp)/'snapshot.csv'
        try:
            both.to_csv(sync.SNAPSHOT,index=False)
            data=app.results('byol')
            score=data[(data.method=='pc_every_vote') & (data.condition=='clean') & data.budget.eq(100)]
            np.testing.assert_allclose(score.mlp,[row.mlp])
            a=app.results('imagenet50',released=True)
            assert not a.duplicated(['method','condition','budget']).any()
        finally:
            sync.SNAPSHOT=snap
    print('Partial, duplicated, changed and mismatched Phoenix records checked.')


if __name__=='__main__':
    test()
