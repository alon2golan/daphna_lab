"""CPU refits on exact reference selections for the fixed human-label condition."""
from functools import lru_cache
from pathlib import Path
import sys
import numpy as np
import pandas as pd
from pilot import HERE,BASE,ABL,membership,metadata,validated

RAW=Path('/private/tmp/cov-ref-npc-20261215')
BUDGETS=range(100,1401,100)
METHODS=['maxherding','uherding','released_uherding','npc']


@lru_cache(None)
def archive(bank,m):
    if m=='npc':
        df=pd.read_csv(ABL.parent/'npc/accuracy.csv').query('bank==@bank')
    elif m=='released_uherding':
        if bank=='byol':
            df=pd.read_csv(BASE/'adaptive_coverage/published_uherding/accuracy.csv')
        else:
            df=pd.read_csv(HERE/'archive_native.csv').query('bank==@bank and method==@m')
    else:
        df=pd.read_csv(BASE/'adaptive_coverage/split_20261208/exports'/bank/'accuracy.csv').query('method==@m')
    return df[df.condition.eq('cifar100n')].set_index('budget')


def checked(bank,case,m,b,eligible,y):
    assert case=='cifar100n' and bank in ['byol','simclr']
    if m=='npc':
        path=ABL.parent/'npc'/bank/'retained/cifar100n.npz'
        ids=np.load(path)[f'local_{b}']
    elif m=='uherding':
        ids=np.load(ABL/'long_grid'/f'{bank}_initial.npz')[case][:b]
    elif m=='maxherding':
        ids=np.load(ABL/'long_grid/orders'/bank/'maxherding.npz')['ids'][:b]
    elif bank=='byol' and m=='released_uherding':
        folder=RAW/'cifar100_published_uherding_byol_20261203/trajectories/cifar100n_released_uherding_byol'
        with np.load(folder/f'query_{b:04d}/history.npz') as a:
            ids=np.r_[a['previous'],a['picked']]
            np.testing.assert_array_equal(y[ids[-100:]],a['answers'])
    elif bank=='simclr' and m=='released_uherding':
        ids=np.load(RAW/'prototype_paper_controls_20261211/simclr/orders/cifar100n/released_uherding.npz')['local'][:b]
    else:
        raise ValueError(m)
    row=archive(bank,m).loc[b]
    assert len(ids)==len(set(ids))==(int(row.fitted_count) if m=='npc' else b)
    assert ids.min()>=0 and ids.max()<len(y)
    assert membership(eligible[ids],y[ids])==row.membership_key,(bank,b,m)
    assert row.annotation_sha256==metadata(bank)['annotations'][case][1]
    return ids


def fit(bank):
    import local_check
    local_check.torch.set_num_threads(2)
    local_check.run(bank,['cifar100n'],METHODS,BUDGETS,external=checked)


CANDIDATES=['pc_closer_every_decay','pc_switch_cover']


def report():
    parts=[]
    for bank in ['byol','simclr']:
        _,_,_,eligible,labels,_,_=validated(bank)
        for m in [*METHODS,'unit',*CANDIDATES]:
            folder=HERE/bank/('human_cpu' if m in METHODS else 'cpu')
            d=pd.read_csv(folder/f'cifar100n_{m}.csv')
            assert d.budget.tolist()==list(BUDGETS) or sorted(d.budget)==list(BUDGETS)
            assert d.method.eq(m).all() and d.seed.eq(0).all() and d.bank.eq(bank).all()
            assert d.annotation_sha256.eq(metadata(bank)['annotations']['cifar100n'][1]).all()
            for row in d.itertuples():
                if m in METHODS:
                    ids=checked(bank,'cifar100n',m,row.budget,eligible,labels['cifar100n'])
                else:
                    ids=np.load(HERE/bank/'orders/cifar100n'/f'{m}.npz')['local'][:row.budget]
                assert membership(eligible[ids],labels['cifar100n'][ids])==row.membership_key
            parts.append(d.replace({'method':{'unit':'probcover'}}))
    all_scores=pd.concat(parts).sort_values(['bank','budget','method'])
    scores=all_scores.pivot(index=['bank','budget'],columns='method',values='cpu_mlp')
    assert scores.shape==(28,5+len(CANDIDATES)) and scores.notna().all().all()
    refs=scores.drop(columns=CANDIDATES)
    refs['best3']=refs[['maxherding','probcover','uherding']].max(axis=1)
    refs['including_published']=refs.drop(columns=['npc']).max(axis=1)
    refs['including_npc']=refs.max(axis=1)
    for m in CANDIDATES:
        assert scores.loc[(slice(None),100),'probcover'].equals(scores.loc[(slice(None),100),m])
        gap=refs.rsub(scores[m],axis=0).round(6)
        print(m,pd.concat([gap.gt(0).groupby(level=0).sum(),gap.groupby(level=0).mean()]).round(3).to_string())
    prior=HERE/'human_cpu.csv'
    if prior.is_file():
        old=pd.read_csv(prior)
        matched=old.merge(all_scores,on=[c for c in old if c!='cpu_mlp'],validate='one_to_one')
        assert len(matched)==len(old)
        np.testing.assert_allclose(matched.cpu_mlp_x,matched.cpu_mlp_y,rtol=0,atol=1e-6)
    all_scores.to_csv(prior,index=False,float_format='%.6f')


if __name__=='__main__':
    if sys.argv[1]=='report':report()
    elif sys.argv[1]=='verify':
        for b in ('byol','simclr'):
            _,_,_,e,y,_,_=validated(b)
            for m in METHODS:
                for k in BUDGETS:checked(b,'cifar100n',m,k,e,y['cifar100n'])
                print('Checked',b,m)
    else:fit(sys.argv[1])
