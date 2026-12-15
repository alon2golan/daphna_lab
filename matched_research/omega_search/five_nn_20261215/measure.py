"""Use exactly the archived orders. All four basic selectors are independent of label values."""
from pathlib import Path
import sys

import numpy as np
import pandas as pd

HERE=Path(__file__).resolve().parent
ROOT=HERE.parent
sys.path.insert(0,str(ROOT/'classifier_grid_20261212'))
from core import gallery, labeled, plural, frozen
from bank import local, membership, metadata, validated
from fetch import P

BANKS=('byol','simclr','imagenet50')
METHODS=('maxherding','probcover','uncovered_support','radius_count')
FILES={
    'byol':{'uncovered_support':'cifar100_residual_support_20261203/geometry_uncovered_support.npz',
            'radius_count':'cifar100_covsplit_20261208/byol/orders/clean_radius_count.npz'},
    'simclr':{'uncovered_support':'cifar100_covsplit_20261208/simclr/orders/geometry/uncovered_support.npz',
              'radius_count':'cifar100_covsplit_20261208/simclr/orders/clean/radius_count.npz'},
    'imagenet50':{key:f'cov085_20261215/orders/clean/{key}.npz' for key in METHODS},
}


def run(bank):
    # Validates the complete clean CIFAR-100 vector and fixed human SHA before indexing.
    train,_,_,eligible,observed,test,truth=validated(bank)
    if bank!='imagenet50':
        assert 'cifar100n' in observed
    ann=metadata(bank)['annotations']
    unit=frozen()['unit']
    train,test=unit(train),unit(test)
    origin=ROOT/'adaptive_coverage/split_20261208/exports'/bank/'accuracy.csv'
    frame=pd.read_csv(ROOT/'cov085_20261215/basic.csv' if bank=='imagenet50' else origin)
    ref=frame.set_index(['method','condition','budget'])
    assert ref.index.is_unique
    rows=[]
    for method in METHODS:
        if method in FILES[bank]:
            with np.load(local(P/FILES[bank][method]),allow_pickle=False) as h:
                ids=h['local']
                np.testing.assert_array_equal(eligible[ids],h['rows'])
        else:
            ids=labeled(bank,method,'clean',eligible,observed['clean'])
        assert len(ids)==len(set(ids))==2000 and min(ids)>=0 and max(ids)<len(eligible)
        near=gallery(train,test,ids)
        for step,b in enumerate(range(100,2001,100)):
            assert np.isin(near[step],ids[:b]).all()
            for case,y in observed.items():
                saved=ref.loc[method,case,b]
                key=membership(eligible[ids[:b]],y[ids[:b]])
                assert key==saved.membership_key,(bank,method,case,b)
                if 'annotation_sha256' in saved:
                    assert saved.annotation_sha256==ann[case][1]
                votes=y[near[step]]
                one=100*np.mean(votes[:,0]==truth)
                assert abs(one-saved.one_nn)<0.1,(bank,method,case,b,one,saved.one_nn)
                five=100*np.mean(plural(votes)==truth)
                rows.append(dict(bank=bank,method=method,condition=case,budget=b,seed=0,
                    radius=(.85 if bank=='imagenet50' else .65) if method!='maxherding' else np.nan,
                    fitted_count=b,membership_key=key,annotation_sha256=ann[case][1],
                    one_nn=one,five_nn=five,mlp=saved.mlp))
        print(bank,method,len(rows),flush=True)
    pd.DataFrame(rows).to_csv(HERE/f'{bank}.csv',index=False,float_format='%.6f')


if __name__=='__main__':
    assert sys.argv[1] in BANKS
    run(sys.argv[1])
