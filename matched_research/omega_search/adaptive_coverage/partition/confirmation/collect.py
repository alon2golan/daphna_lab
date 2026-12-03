"""Combine matched frozen native candidate results with their archived reference arms."""
import argparse
from pathlib import Path

import pandas as pd

HERE=Path(__file__).resolve().parent
OMEGA=HERE.parents[2]
METHOD='partition_population'
REFS=('maxherding','uherding','bootstrap')
HUMAN='fbe91e5598e2311cdd78a17f0123c76b4000446c044027f5584f096597fe5319'
EXTRA=('asym20','asym30','asym50','cifar100n')
KEEP=['condition','method','budget','seed','noise_draw','mlp','one_nn','membership_key','annotation_sha256','reused','scope']


def save(data, path, subsets, methods, budgets):
    data=data[KEEP].copy()
    data['noise_draw']=data.noise_draw.fillna('fixed-human').astype(str).str.removesuffix('.0')
    if not data[['mlp','one_nn']].apply(lambda s:s.between(0,100).all()).all() or data.membership_key.isna().any():
        raise ValueError('Missing native outputs')
    output=[]
    for key,group in data.groupby(['condition','seed','noise_draw']):
        c,seed,draw=key
        expected=pd.MultiIndex.from_product([methods,budgets],names=['method','budget'])
        if (not group.set_index(['method','budget']).index.sort_values().equals(expected.sort_values())
                or group.annotation_sha256.nunique()!=1 or (c=='cifar100n' and group.annotation_sha256.iat[0]!=HUMAN)):
            raise ValueError(f'Unmatched comparison {key}')
        if 100 in budgets:
            warm=group.query('budget==100')
            if warm.membership_key.nunique()!=1 or warm.one_nn.round(4).nunique()!=1:
                raise ValueError(f'Unmatched first 100 purchases {key}')
            if c!='cifar100n' and warm.mlp.nunique()!=1:
                raise ValueError('Fresh common model mismatch')
        for metric in ('mlp','one_nn'):
            g=group.query('budget>=400').pivot(index='budget',columns='method',values=metric)
            delta=g[list(REFS)].rsub(g[METHOD],axis=0).round(4)
            simultaneous=int(delta.gt(0).all(axis=1).sum())
            per_ref=(delta.mean().ge(.5)&delta.gt(0).sum().ge(14)).all() if len(g)==17 else None
            for ref in methods:
                if ref==METHOD:
                    continue
                d=(g[METHOD]-g[ref]).round(4)
                output.append(dict(condition=c,seed=seed,noise_draw=draw,metric=metric,reference=ref,n=len(d),
                                   mean_pp=d.mean(),wins=int(d.gt(0).sum()),ties=int(d.eq(0).sum()),
                                   simultaneous_wins=simultaneous,all_per_reference_gate=per_ref,
                                   simultaneous_gate=(bool(per_ref) and simultaneous>=14) if len(g)==17 else None))
    if len(output)!=subsets*2*(len(methods)-1):
        raise ValueError('Missing expected distinct primary or secondary comparisons')
    data.sort_values(['seed','noise_draw','condition','method','budget']).to_csv(HERE/path,index=False)
    pd.DataFrame(output).to_csv(HERE/path.replace('.csv','_summary.csv'),index=False,float_format='%.5f')


def primary(directory):
    archive=pd.read_csv(OMEGA/'backup_consensus/asym40_validation/accuracy.csv',dtype={'noise_draw':str})
    methods=(*REFS,'js',METHOD)
    archive=archive[archive.method.isin(methods)].assign(reused=True,scope='primary')
    original=pd.read_csv(HERE.parent/'accuracy.csv')
    human=original.query('condition=="cifar100n" and method==@METHOD').assign(noise_draw='fixed-human',reused=True,scope='primary')
    parts=[archive,human]
    for draw in (20261231,20270101):
        own=pd.read_csv(directory/'primary'/str(draw)/'asym40.csv',dtype={'noise_draw':str}).assign(reused=False)
        if not own.seed.eq(0).all() or set(own.noise_draw)!={str(draw)}:
            raise ValueError('Wrong primary draw or evaluation seed')
        parts.append(own)
    save(pd.concat(parts,ignore_index=True),'accuracy.csv',3,methods,list(range(100,2001,100)))


def five(directory,partial=False):
    archive=pd.read_csv(OMEGA/'adaptive_coverage/density/confirmation/accuracy.csv')
    reference=archive[archive.method.isin(REFS)&archive.condition.isin(EXTRA)].copy().assign(reused=True,scope='five')
    parts=[reference]
    for head,draw in ((101,20261215),(202,20261216)):
        for c in EXTRA:
            own=pd.read_csv(directory/'five'/str(head)/f'{c}.csv').assign(reused=False)
            if not own.seed.eq(head).all() or (c!='cifar100n' and not own.noise_draw.eq(draw).all()):
                raise ValueError('Wrong additional draw or head')
            parts.append(own)
    data=pd.concat(parts,ignore_index=True)
    if partial:
        # Publish only complete five-budget, four-arm comparisons; count missing pairs explicitly upstream.
        data=data.groupby(['seed','condition'],group_keys=False).filter(lambda x:len(x)==20)
    count=data.groupby(['seed','condition']).ngroups if partial else 8
    if count:
        save(data,'extras.csv',count,(*REFS,METHOD),[400,800,1200,1600,2000])
    if partial:
        print(f'Verified {count}/8 additional pool-condition comparisons')


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('scope',choices=['primary','five'])
    p.add_argument('directory',type=Path)
    p.add_argument('--partial',action='store_true')
    a=p.parse_args()
    primary(a.directory) if a.scope=='primary' else five(a.directory,a.partial)
