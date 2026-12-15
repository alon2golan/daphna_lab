"""Audit 20 paired checkpoints per noise condition, then aggregate through 1,400."""
import numpy as np
import pandas as pd
from peer_grid import IDX,baseline
from neighbor_radius import VARIANTS
from closer_gap import GAPS
from noise_transfer import BUDGETS,HERE,FIXED,RULES
KEY=['bank','condition','budget']
REFS=['fine_pc','maxherding','uherding','best3','npc','all','combined','disagreement']

def load_orders(tag,methods):
    out=[]
    for b,r in FIXED.items():
        parent=pd.read_csv(HERE/f'scale_scores_{b}.csv')
        p=parent[parent.method.eq('plain')&parent.radius.eq(r)]
        frame=pd.read_csv(HERE/f'{tag}_{b}.csv')
        n=180 if b=='imagenet50' else 200
        assert len(p)==n and len(frame)==n*len(methods)
        assert sorted(frame.method.unique())==sorted(methods)
        assert frame.radius.eq(r/1000).all() and frame.one_nn.between(0,100).all()
        assert frame.seed.eq(0).all() and frame.membership_key.str.fullmatch('[a-f0-9]{64}').all()
        assert frame.changed.between(0,frame.budget-100).all()
        assert not frame.duplicated(KEY+['method']).any()
        audit=frame.merge(p,on=KEY+['annotation_sha256','seed'],validate='many_to_one')
        assert len(audit)==len(frame)
        first=audit[audit.budget.eq(100)]
        assert first.membership_key_x.eq(first.membership_key_y).all()
        np.testing.assert_allclose(first.one_nn_x,first.one_nn_y,atol=1e-6)
        ids=np.load(HERE/f'{tag}_{b}.npz')
        old=np.load(HERE/f'scale_{b}.npz')[f'plain_{r}']
        for (c,m),g in frame.groupby(['condition','method']):
            x=ids[c+'_'+m]
            assert len(x)==len(np.unique(x))==2000 and x.min()>=0 and x.max()<(57847 if b=='imagenet50' else 45000)
            np.testing.assert_array_equal(x[:100],old[:100])
            assert g.budget.tolist()==list(BUDGETS)
            assert [len(np.setdiff1d(x[:n],old[:n])) for n in BUDGETS]==g.changed.tolist()
        out.append(frame)
    return pd.concat(out,ignore_index=True)

def controls():
    f=baseline().merge(pd.read_csv(HERE/'peer_grid.csv')[IDX+['fine_pc','fine_radius']],on=IDX,validate='one_to_one')
    assert f.fine_radius.eq(f.bank.map(FIXED)/1000).all() and len(f)==980
    for name in ['best3','all','combined']:
        f[name]=f[[name,'fine_pc']].max(axis=1,skipna=False)
    return f

def summarize(df,methods):
    s=df[df.budget.le(1400)]
    out=[]
    for (b,c),part in s.groupby(['bank','condition']):
        assert len(part)==14
        for m in methods:
            for r in REFS:
                d=(part[m]-part[r]).round(6)
                assert d.notna().all()
                out.append(dict(bank=b,condition=c,method=m,reference=r,wins=d.gt(0).sum(),
                                ties=d.eq(0).sum(),mean_pp=d.mean(),min_pp=d.min()))
    return pd.DataFrame(out)

def show(s,cols):
    t=s.copy()
    t['group']=t.condition.str.replace(r'\d+$','',regex=True)
    a=t[t.reference.isin(cols)].groupby(['method','reference','group']).agg({'wins':'sum','mean_pp':'mean'})
    print(a.round(2))
    sub=t[t.group.isin(['sym','asym'])&t.reference.eq('best3')]
    print(sub.groupby(['method','bank','group']).agg({'wins':'sum','mean_pp':'mean'}).round(2))

def write():
    data=pd.concat([load_orders('noise_fixed',RULES),load_orders('noise_radius',VARIANTS),
                    load_orders('noise_gap',GAPS)],ignore_index=True)
    assert data.groupby(KEY).annotation_sha256.nunique().eq(1).all()
    assert len(data)==6860
    data.to_csv(HERE/'noise_comparison.csv',index=False,float_format='%.7f')
    df=controls().merge(data.pivot(index=KEY,columns='method',values='one_nn').reset_index(),on=KEY,validate='one_to_one')
    assert len(df)==980
    s=summarize(df,RULES+VARIANTS+GAPS)
    s.to_csv(HERE/'noise_scores.csv',index=False,float_format='%.7f')
    show(s,['best3','npc','combined','disagreement'])

if __name__=='__main__':write()
