"""Join scores only after verifying split, label, method and horizon alignment."""
import pandas as pd
import numpy as np
from transfer_table import BANKS, EXTRA, HERE

FERMAT=[f'fermat{p}{s}' for p in (2,3,5) for s in ('','_self')]
PATHS=[f'path{p}_{s}' for p in (2,3) for s in ('spread','source')]
STARTS=[f'first{p}_{s}' for p in (3,5) for s in ('source','spread','plain')]
LINKS=[f'{mode}_{s}' for mode in ('mutual','either','forward') for s in ('source','spread')]
CANDIDATES=[*LINKS,'cold_source','cold_spread',*PATHS,*STARTS]
KEYS=['bank','condition','radius','budget','seed','annotation_sha256']

def joined(b):
    tag='transfer' if b in EXTRA else 'coherence'
    candidate=pd.read_csv(HERE/f'{tag}_{b}.csv')
    candidate=candidate[candidate.method.eq('cold_source')]
    rows=pd.concat([pd.read_csv(HERE/f'{s}_{b}.csv') for s in ('fermat','path','first','links')],ignore_index=True)
    assert len(rows)==len(candidate)*(len(FERMAT)+len(PATHS)+len(STARTS)+len(LINKS))
    assert rows.one_nn.between(0,100).all() and rows.seed.eq(0).all()
    assert set(rows.method)==set(FERMAT+PATHS+STARTS+LINKS)
    check=rows.merge(candidate[KEYS],on=KEYS,validate='many_to_one')
    assert len(check)==len(rows)
    for p in (3,5):
        d=rows[rows.budget.eq(100)&(rows.method.eq(f'fermat{p}_self')|rows.method.str.startswith(f'first{p}_'))]
        assert d.groupby('condition').membership_key.nunique().eq(1).all()
    scores=rows.pivot(index=['bank','condition','radius','budget'],columns='method',values='one_nn')
    assert scores.notna().all().all()
    return scores.reset_index()

def collect():
    extra=pd.concat([joined(b) for b in BANKS])
    original=pd.concat([pd.read_csv(HERE/f'{tag}.csv') for tag in ['spread','transfer_extra']])
    table=original.merge(extra,on=['bank','condition','radius','budget'],validate='one_to_one')
    assert len(table)==980
    extra.to_csv(HERE/'fermat_grid.csv',index=False,float_format='%.6f')
    out=[]
    for (b,c),d in table[table.budget.le(1400)].groupby(['bank','condition']):
        t=d.copy()
        t['best3']=t[['maxherding','uherding','plain','probcover']].max(axis=1,skipna=False)
        t['paths']=t[FERMAT].max(axis=1,skipna=False)
        t['combined']=t[['all','paths']].max(axis=1,skipna=False)
        for name in CANDIDATES:
            for ref in ['plain','best3','paths','all','combined','cold_source','cold_spread']:
                s=(t[name]-t[ref]).round(6)
                assert len(s)==14 and not s.isna().any()
                out.append(dict(bank=b,condition=c,method=name,reference=ref,wins=s.gt(0).sum(),ties=s.eq(0).sum(),mean_pp=s.mean()))
    result=pd.DataFrame(out)
    result.to_csv(HERE/'fermat_summary.csv',index=False,float_format='%.6f')
    for ref in ('best3','combined'):
        z=result.query('condition=="clean" and reference==@ref').copy()
        z['cell']=[f'{w}/{g:+.2f}' for w,g in zip(z.wins,z.mean_pp)]
        print(ref,z.pivot(index='method',columns='bank',values='cell').to_string())

if __name__=='__main__':collect()
