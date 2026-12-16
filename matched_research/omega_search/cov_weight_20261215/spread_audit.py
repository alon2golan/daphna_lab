"""Compare labeled-set composition, after acquisition, under common clean and human labels."""
import sys
import numpy as np
import pandas as pd
from consensus import HERE,BANKS,inputs,pilot,cases
from consensus_cpu import history,published
from evidence import centered
from direction_interval import original
from noise_cpu import FIXED
from supported_votes import order as product_order


def selections(b,c,e,v):
    return {'now3':np.load(HERE/f'immediate_orders_{b}.npz')['now3_scalar'],
            'published':published(b,c,e,v),'maxherding':original(b,c,'maxherding',e),
            'uherding':original(b,c,'uherding',e),
            'fine_pc':np.load(HERE/f'scale_{b}.npz')[f'plain_{FIXED[b]}'],
            'consensus':history(b,c,'consensus'),'calibrated':history(b,c,'calibrated'),
            'live_product':product_order(b,c,'live_product')[0]}


def audit(b, study=None):
    x,_,_,e,y,_,_,near,z,ann=inputs(b)
    assert b=='imagenet50' or 'cifar100n' in y
    filename='consensus_readouts' if study is None else study.__name__+'_mlp'
    refs=pd.read_csv(HERE/(filename+'.csv')).set_index(['bank','condition','method','budget'])
    assert near.shape[0]==len(x)
    incoming=np.bincount(near.ravel(),minlength=len(x))
    centered_x=centered(x)
    rows=[]
    for c in cases(b):
        paths=selections(b,c,e,y[c]) if study is None else {m:study.history(b,c,m) for m in study.RULES}
        for m,a in paths.items():
            a=a[:1400]
            f=centered_x[a].astype(float)
            kernel=f@f.T
            sim=x[a]@x[a].T
            np.fill_diagonal(sim,-np.inf)
            gs=np.square(z[a]@z[a].T)
            for n in range(100,1401,100):
                ids=a[:n]
                ref=refs.loc[b,c,m,n]
                labels=y[c][ids]
                assert pilot.membership(e[ids],labels)==ref.membership_key
                assert ref.annotation_sha256==ann[c][1]
                den=np.bincount(labels,minlength=z.shape[1])
                diff=labels[:,None]!=labels
                nn=sim[:n,:n]
                a_nn=nn.argmax(1)
                k=kernel[:n,:n]
                rows.append(dict(bank=b,condition=c,method=m,budget=n,seed=0,
                          annotation_sha256=ann[c][1],membership_key=ref.membership_key,
                          cpu_mlp=ref.cpu_mlp,one_nn=ref.one_nn,classes=(den>0).sum(),
                          effective_classes=n*n/np.sum(den*den),incoming=incoming[ids].mean(),
                          purity=(labels[a_nn]==labels).mean(),nearest=nn.max(1).mean(),
                          mean_same=(k[~diff].sum()-np.trace(k))/max(1,(~diff).sum()-n),
                          mean_diff=k[diff].mean(),rank=n*n/(k*k).sum(),
                          graph_rank=n*n/gs[:n,:n].sum(),
                          rival=np.where(diff,nn,-np.inf).max(1).mean()))
    d=pd.DataFrame(rows)
    assert d.notna().all().all() and len(d)==14*len(paths)*len(cases(b))
    prefix='spread' if study is None else study.__name__
    d.to_csv(HERE/f'{prefix}_audit_{b}.csv',index=False,float_format='%.8f')
    print(d[d.budget.ge(400)&d.condition.eq('clean')].groupby('method').mean(numeric_only=True).round(3))


def combine():
    raw=pd.concat([pd.read_csv(HERE/f'{study}_audit_{b}.csv') for b in BANKS
                  for study in ['spread','class_rank']])
    key=['bank','condition','method','seed','budget','annotation_sha256','membership_key']
    expected=pd.concat([pd.read_csv(HERE/(stem+'.csv')) for stem in ['consensus_readouts','class_rank_mlp']])
    matches=raw.merge(expected,on=key,validate='one_to_one')
    assert len(matches)==len(raw)==700
    for col in ['cpu_mlp','one_nn']:
        np.testing.assert_allclose(matches[col+'_x'],matches[col+'_y'],atol=1.e-6)
    raw.to_csv(HERE/'class_rank_composition.csv',index=False,float_format='%.8f')
    print(raw.query('condition=="clean" and budget>=400 and method in ["rank_only", "calibrated", "published", "now3"]')
          .groupby(['bank','method'])[['cpu_mlp','one_nn','effective_classes','purity','mean_same','rank']].mean().round(3).to_string())


if __name__=='__main__':
    if sys.argv[1]=='combine':combine()
    elif len(sys.argv)==2:
        audit(sys.argv[1])
    else:
        import class_rank
        assert sys.argv[1]=='class_rank'
        audit(sys.argv[2],class_rank)
