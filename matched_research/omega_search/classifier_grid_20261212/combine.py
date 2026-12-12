"""Publish one verified row per downstream comparison. Missing accuracy stays missing."""
from pathlib import Path
import numpy as np
import pandas as pd

ROOT=Path(__file__).resolve().parent
LIB=ROOT.parent
UI=ROOT.parents[2]/'vast_herding_dashboard_20261120'
HEADS=['local','global','one_nn','mlp','five_nn']
KEY=['bank','method','condition','budget','seed','draw']
CONTRACT=KEY+['membership_key','annotation_sha256','test_count','fitted_count','radius']+HEADS
EXPECTED={'byol':10000,'simclr':10000,'barlow':10000,'moco':10000,'imagenet50':2500,'stl10':8000,'tinyimagenet':10000}
HUMAN_SHA='fbe91e5598e2311cdd78a17f0123c76b4000446c044027f5584f096597fe5319'


def save(data,path):
    tmp=path.with_suffix('.pending')
    data.to_csv(tmp,index=False,float_format='%.6f')
    tmp.replace(path)


def inputs():
    for f in sorted((ROOT/'main').glob('*/accuracy.csv')):
        data=pd.read_csv(f)
        yield data
        if f.parent.name=='imagenet50':
            # Purity calibration reused exactly the historical graph for this bank.
            calibration=pd.read_json(LIB/'matched_radius_20261212/imagenet50/calibration.json',typ='series')
            assert calibration['reused'] and calibration['radius']==.65
            baseline=data[data.method.eq('probcover')]
            check=data[data.method.eq('pc_calibrated')]
            assert len(check)==126 and len(check.merge(baseline,on=['condition','budget','membership_key','annotation_sha256']))==126
            yield baseline[baseline.budget>1400].assign(method='pc_calibrated')
    for f in [ROOT/'extra/accuracy.csv',ROOT/'extension/accuracy.csv',ROOT/'tiny/accuracy.csv']:
        if f.is_file():
            yield pd.read_csv(f)
    emitted=ROOT/'npc/accuracy.csv'
    if emitted.is_file() and len(pd.read_csv(emitted))==975:
        yield pd.read_csv(emitted)
    else:
        for f in sorted((ROOT/'npc').glob('*/readouts.csv')):
            measured=pd.read_csv(f)
            files=list((f.parent/'native').glob('*.csv'))
            if files:
                fits=pd.concat([pd.read_csv(q) for q in files])
                join=['bank','method','condition','seed','budget','membership_key','annotation_sha256','fitted_count','test_count']
                measured=measured.merge(fits[join+['mlp']],how='left',on=join,validate='one_to_one')
                assert measured.mlp.count()==len(fits)
            else:
                measured['mlp']=np.nan
            yield measured
    for f in sorted((ROOT/'tuned').glob('*/accuracy.csv')):
        d=pd.read_csv(f)
        bank=f.parent.name
        if bank!='simclr':
            path=LIB/'radius_winners_20261212'/bank/'native'
            raw=list(path.glob('*_unit_tuned.csv'))
            if raw:
                fits=pd.concat([pd.read_csv(p) for p in raw])
                fields=['bank','budget','seed','annotation_sha256','condition','membership_key','test_count']
                assert fits.method.eq('unit_tuned').all()
                d=d.drop(columns='mlp').merge(fits[fields+['mlp']],how='left',on=fields,validate='one_to_one')
                assert d.mlp.count()==len(fits)
        yield d


def combine():
    data=pd.concat(inputs(),ignore_index=True)
    data['draw']=data.draw.fillna(0).astype('int64')
    if 'npc_linear' not in data:
        data['npc_linear']=np.nan
    d=data[CONTRACT+['npc_linear']].sort_values(KEY,ignore_index=True)
    assert not d.duplicated(KEY).any(),d[d.duplicated(KEY)].head()
    assert d.seed.eq(0).all() and d.budget.mod(100).eq(0).all()
    assert d.test_count.eq(d.bank.map(EXPECTED)).all() and d.fitted_count.between(1,d.budget).all()
    assert d.fitted_count.eq(d.budget).where(d.method!='npc',True).all()
    assert d.loc[d.fitted_count<5,'five_nn'].isna().all()
    assert d.groupby(['bank','draw','condition']).annotation_sha256.nunique().eq(1).all()
    assert all(d[c].str.fullmatch('[0-9a-f]{64}').all() for c in ['membership_key','annotation_sha256'])
    assert d[d.condition=='cifar100n'].annotation_sha256.eq(HUMAN_SHA).all()
    assert not set(d.method)-{'maxherding','uherding','npc','probcover','pc_calibrated','pc_tuned'}
    assert d.loc[d.method.str.startswith(('probcover','pc_')),'radius'].between(0,2).all()
    for h in HEADS:
        assert d[h].dropna().between(0,100).all()
    # Preserve sparse measured curves and never substitute a linear NPC model for an MLP.
    assert d[HEADS].notna().any(axis=1).all()
    count=d.groupby(['bank','method'])[HEADS].count()
    save(count.reset_index(),ROOT/'coverage.csv')
    save(d,UI/'classifier_scores.csv')
    print(count.to_string())
    print('Complete paired cells',len(d.dropna(subset=HEADS)),'of',len(d))
    base=d.query("method in ['uherding','maxherding','pc_calibrated','npc'] and budget<=1400").dropna(subset=HEADS).copy()
    base['regime']=base.condition.str.replace(r'^(a?sym)\d+$',r'\1',regex=True)
    rows=[]
    for (b,m,r),g in base.groupby(['bank','method','regime']):
        for name in ['local','global']:
            for ref,heads in [('mlp',['mlp']),('global',['global']),('best_standard',['mlp','one_nn','five_nn'])]:
                if ref==name: continue
                delta=(g[name]-g[heads].max(axis=1)).round(6)
                rows.append(dict(bank=b,method=m,regime=r,classifier=name,reference=ref,cells=len(delta),
                    wins=(delta>0).sum(),ties=(delta==0).sum(),mean_pp=delta.mean()))
    save(pd.DataFrame(rows),ROOT/'summary.csv')
    # Symmetric/asymmetric counts include each rate separately and every budget.
    # Paired comparisons use the intersection for each head pair, even while MLP fits run.
    group=d.query("method in ['uherding','maxherding','pc_calibrated','npc'] and budget<=1400").copy()
    group['regime']=group.condition.str.replace(r'^(a?sym)\d+$',r'\1',regex=True)
    entries=[]
    for (bank,regime),g in group.groupby(['bank','regime']):
        for head in ('local','global'):
            for ref,others in [('global',['global']), ('mlp',['mlp']), ('1NN',['one_nn']),
                               ('5NN',['five_nn']), ('best_standard',['mlp','one_nn','five_nn'])]:
                if ref==head:
                    continue
                pair=g.dropna(subset=[head,*others])
                if pair.empty:
                    continue
                delta=(pair[head]-pair[others].max(axis=1)).round(6)
                entries.append(dict(bank=bank,regime=regime,head=head,reference=ref,wins=int(delta.gt(0).sum()),
                                    ties=int(delta.eq(0).sum()),paired=len(pair),possible=len(g),mean_pp=delta.mean()))
    save(pd.DataFrame(entries),ROOT/'by_regime.csv')


if __name__=='__main__':
    combine()
