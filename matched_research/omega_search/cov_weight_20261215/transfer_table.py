"""Aggregate exact matched comparisons on five feature banks without imputing missing rivals."""
from pathlib import Path
import pandas as pd
import numpy as np
import sys
HERE=Path(__file__).resolve().parent
BASE=HERE.parent
EXTRA=('moco','barlow')
BANKS=['byol','simclr','imagenet50',*EXTRA]
ARMS=['spread','cold_spread','nearest_spread','source','cold_source','nearest_source']
IDX=['condition','budget']
KEYS=IDX+['seed','annotation_sha256','membership_key']
def extra_rows(b):
    raw=pd.read_csv(HERE/f'transfer_{b}.csv')
    ref=pd.read_csv(BASE/f'adaptive_coverage/split_20261208/exports/{b}/accuracy.csv')
    # The split archive reports all-label NPC. Use the original retained-set evaluation.
    npc=pd.read_csv(BASE/'classifier_grid_20261212/npc/accuracy.csv')
    npc=npc[npc.bank.eq(b)]
    assert len(npc)==200 and npc.method.eq('npc').all() and npc.fitted_count.between(1,npc.budget).all()
    rp=pd.concat([ref[ref.method.isin(['probcover','maxherding','uherding'])],npc[ref.columns]])
    d=raw.merge(rp,on=KEYS+['method'],validate='one_to_one')
    assert len(d)==200 and d.method.eq('probcover').all()
    np.testing.assert_allclose(d.one_nn_x,d.one_nn_y,atol=1e-6)
    original=pd.concat([raw[raw.method.isin(ARMS)],rp],ignore_index=True)
    assert original.seed.eq(0).all() and original.groupby('condition').annotation_sha256.nunique().eq(1).all()
    t=original.pivot(index=IDX,columns='method',values='one_nn')
    assert t.shape==(200,10) and t.notna().all().all()
    t['plain']=t.probcover
    t['strongest']=t[['maxherding','uherding','probcover']].max(axis=1)
    t['all']=t[['strongest','npc']].max(axis=1)
    return t.reset_index().assign(bank=b,radius=.65)

def data():
    extra=pd.concat([extra_rows(b) for b in EXTRA])
    extra.to_csv(HERE/'transfer_extra.csv',index=False,float_format='%.6f')
    df=pd.concat([pd.read_csv(HERE/'spread.csv'),extra],ignore_index=True)
    df['best3']=df[['plain','probcover','maxherding','uherding']].max(axis=1,skipna=False)
    df['plus_npc']=df[['best3','npc']].max(axis=1,skipna=False)
    assert len(df)==980 and not df.duplicated(['bank',*IDX]).any()
    stats=[]
    for limit in (1400,2000):
        for (b,c),g in df[df.budget.le(limit)].groupby(['bank','condition']):
            for m in ARMS:
                for r in ['plain','maxherding','uherding','published','npc','strongest','best3','plus_npc','all']:
                    x=g[m].sub(g[r]).round(6)
                    if x.isna().any():continue
                    assert len(x)==limit//100
                    stats.append(dict(bank=b,condition=c,method=m,reference=r,limit=limit,wins=x.gt(0).sum(),
                                 ties=x.eq(0).sum(),mean_pp=x.mean(),minimum=x.min()))
    results=pd.DataFrame(stats)
    results.to_csv(HERE/'transfer_summary.csv',index=False,float_format='%.6f')
    subset=results.query('condition=="clean" and method=="cold_source" and limit==1400')
    print(subset.pivot(index='bank',columns='reference',values='mean_pp').round(3).to_string())
    return df

def sensitivity(df):
    summaries=[]
    for b in BANKS:
        if b in EXTRA:
            grid=pd.read_csv(HERE/f'grid_{b}.csv')
            pc=grid[grid.method.eq('probcover')]
            validation=pc[pc.condition.eq('clean')].groupby('radius').validation.mean().idxmax()
        else:
            pc=pd.read_csv(BASE/f'radius_screen_20261212/{b}/accuracy.csv')
            validation=np.nan
        scores=pc[pc.condition.eq('clean')].pivot(index='budget',columns='radius',values='one_nn')
        assert scores.notna().all().all() and len(scores)==14
        target=df.query('bank==@b and budget<=1400 and condition=="clean"').set_index('budget')
        parent_radius=target.radius.iloc[0]
        assert scores.mean().idxmax()==parent_radius
        np.testing.assert_allclose(target.plain,scores[parent_radius],atol=.00001)
        strong=scores.max(axis=1)
        delta=(target.cold_source-strong).round(6)
        for r in scores:
            d=(target.cold_source-scores[r]).round(6)
            summaries.append(dict(bank=b,radius=r,paired=r==parent_radius,validation_choice=validation,
                probcover_mean=scores[r].mean(),method_mean=target.cold_source.mean(),wins=d.gt(0).sum(),
                gain=d.mean(),max_by_budget_wins=delta.gt(0).sum(),max_by_budget_gain=delta.mean()))
    result=pd.DataFrame(summaries)
    result.to_csv(HERE/'transfer_radius.csv',index=False,float_format='%.6f')
    print(result[result.paired][['bank','radius','gain','max_by_budget_wins','max_by_budget_gain']].round(3))

if __name__=='__main__':sensitivity(data())
