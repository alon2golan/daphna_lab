"""Classify the plain ProbCover histories picked by exploratory clean-test tuning."""
from core import CACHE, HERE, LIB, gallery, frozen, transforms, membership, plural, validated
from pathlib import Path
import numpy as np
import pandas as pd

TUNED=LIB/'radius_winners_20261212'
RANK=LIB/'radius_screen_20261212'
KEY=['bank','condition','budget','seed','annotation_sha256','membership_key','test_count']


def run(bank):
    source=pd.read_csv(RANK/'paired_winners.csv').query('bank==@bank').copy()
    assert source.radius.nunique()==1 and not source.duplicated(KEY).any()
    if bank=='simclr':
        assert source.radius.eq(.65).all()
        base=pd.read_csv(HERE/'main/simclr/accuracy.csv').query("method=='probcover' and budget<=1400")
        assert len(base.merge(source,on=KEY,validate='one_to_one'))==len(source)
        data=base.copy()
        data['method']='pc_tuned'
    else:
        train,_,_,eligible,labels,test,truth=validated(bank)
        with np.load(TUNED/bank/'orders/unit_tuned.npz') as o:
            ids=o['local']
            np.testing.assert_array_equal(eligible[ids],o['rows'])
        assert len(np.unique(ids))==len(ids)==1400
        ops=frozen()
        maps=transforms(train,test,bank,ops)
        nn=gallery(ops['unit'](train),ops['unit'](test),ids)
        rows=[]
        for case,y in labels.items():
            for step,b in enumerate(range(100,1401,100)):
                chosen=ids[:b]
                known=y[chosen]
                near=y[nn[step]]
                rows.append(dict(method='pc_tuned',condition=case,budget=b,
                    fitted_count=b,membership_key=membership(eligible[chosen],known),
                    five_nn=100*np.mean(plural(near)==truth),one_nn=100*np.mean(near[:,0]==truth),
                    **{k:100*np.mean(ops['predict'](*v,chosen,known)==truth) for k,v in maps.items()}))
        data=pd.DataFrame(rows)
        verify=['condition','budget','membership_key']
        data=data.merge(source[KEY+['radius','one_nn']],on=verify,validate='one_to_one',suffixes=('','_archive'))
        assert len(data)==len(source)
        np.testing.assert_allclose(data.one_nn,data.one_nn_archive,rtol=0,atol=.04001)
        data=data.drop(columns='one_nn_archive')
        data['mlp']=np.nan
    dest=HERE/'tuned'/bank
    dest.mkdir(parents=True,exist_ok=True)
    data.to_csv(dest/'accuracy.csv',index=False,float_format='%.6f')
    print(bank,'tuned radius',data.radius.iloc[0],len(data),flush=True)


if __name__=='__main__':
    for b in ('simclr','byol','imagenet50'):
        run(b)
