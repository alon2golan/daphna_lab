"""Compare against published U where measured and a deliberately unfair retrospective radius ceiling."""
import pandas as pd
import numpy as np
from noise_report import controls,KEY
from direction import HERE,FIXED
from grid_validation import radii

def all_pc():
    checked=[]
    for b in FIXED:
        s=pd.read_csv(HERE/f'scale_scores_{b}.csv')
        s=s[s.method.eq('plain')]
        assert s.bank.eq(b).all() and s.seed.eq(0).all() and s.one_nn.between(0,100).all()
        assert not s.duplicated(KEY+['radius']).any()
        assert set(s.radius)==set(radii(b)) and s.groupby(KEY).size().eq(7).all()
        a=pd.read_csv(HERE/f'immediate_scores_{b}.csv').query('geometry=="now3" and method=="scalar"')
        p=s.merge(a[KEY+['annotation_sha256','seed']],on=KEY+['annotation_sha256','seed'],validate='many_to_one')
        assert len(p)==len(s)==len(a)*7
        checked.append(p[KEY+['radius','one_nn']])
    return pd.concat(checked,ignore_index=True)

def report():
    grid=all_pc()
    # Pick a single radius over the full clean 14-budget horizon. This uses the test set.
    means=grid.query('budget<=1400 and condition=="clean"').groupby(['bank','radius']).one_nn.mean().reset_index()
    chosen=means.loc[means.groupby('bank').one_nn.idxmax()]
    fixed=grid.merge(chosen[['bank','radius']],on=['bank','radius'],validate='many_to_one')
    best=grid.loc[grid.groupby(KEY).one_nn.idxmax()]
    radius=fixed.rename(columns={'radius':'fixed_r','one_nn':'fixed7'}).merge(
        best.rename(columns={'radius':'best_r','one_nn':'any7'}),on=KEY,validate='one_to_one')
    assert len(radius)==980 and (radius.any7>=radius.fixed7).all()
    radius.to_csv(HERE/'immediate_pc.csv',index=False,float_format='%.7f')
    print(chosen.to_string(index=False))
    refs=controls().merge(radius,on=KEY,validate='one_to_one')
    scores=pd.read_csv(HERE/'immediate_raw.csv')
    data=refs.merge(scores[scores.method.eq('scalar')][KEY+['one_nn','geometry']],on=KEY,validate='one_to_many')
    assert len(data)==1960
    data['originals']=data[['best3','published','fixed7']].max(axis=1)
    data['retro']=data[['originals','any7']].max(axis=1)
    data=data[data.budget.le(1400)]
    rows=[]
    for (g,b,c),t in data.groupby(['geometry','bank','condition']):
        assert len(t)==14
        for ref in ['maxherding','uherding','published','plain','fine_pc','fixed7','npc','best3','originals','retro','all']:
            if ref=='published' and b in ('barlow','moco'):continue
            d=(t.one_nn-t[ref]).round(6)
            assert d.notna().all()
            rows.append(dict(geometry=g,bank=b,condition=c,reference=ref,wins=d.gt(0).sum(),ties=d.eq(0).sum(),mean_pp=d.mean(),min_pp=d.min()))
    s=pd.DataFrame(rows)
    s.to_csv(HERE/'immediate_comparisons.csv',index=False,float_format='%.7f')
    p=s.query('condition=="clean" and reference in ("originals","retro","published","fixed7")')
    print(p.assign(result=[f'{i}/{v:+.2f}' for i,v in zip(p.wins,p.mean_pp)]).pivot(index=['geometry','reference'],columns='bank',values='result'))

if __name__=='__main__':report()
