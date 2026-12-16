"""Audit the exact radii, replayed parent selections, and per-checkpoint gains."""
import pandas as pd
import numpy as np
from noise_report import controls,KEY
from direction import HERE, FIXED, METHODS,PARENTS

def check(tag,b,methods,parents,radii=FIXED):
    t=pd.read_csv(HERE/f'{tag}_{b}.csv')
    ref=pd.read_csv(HERE/f'scale_scores_{b}.csv')
    ref=ref[ref.radius.eq(radii[b])].copy()
    idx=KEY+['method']
    assert ref.seed.eq(0).all() and ref.groupby(KEY).annotation_sha256.nunique().eq(1).all()
    ref['method']=ref.method.map({v:k for k,v in parents.items()})
    ref=ref.dropna(subset=['method'])
    assert t.seed.eq(0).all() and t.one_nn.between(0,100).all() and t.radius.eq(radii[b]/1000).all()
    assert set(t.method)==set(methods)|set(parents) and not t.duplicated(idx).any()
    assert t.membership_key.str.fullmatch('[0-9a-f]{64}').all()
    conditions={'clean',*(k+str(i) for k in ['sym','asym'] for i in [20,30,40,50])}
    if b!='imagenet50':conditions.add('cifar100n')
    assert set(t.condition)==conditions and len(t)==len(conditions)*20*(len(methods)+len(parents))
    q=t.merge(ref,on=idx+['seed','annotation_sha256','membership_key'],validate='one_to_one')
    assert len(q)==len(ref)==len(conditions)*20*len(parents)
    np.testing.assert_allclose(q.one_nn_x,q.one_nn_y,atol=1e-6)
    assert t.groupby(KEY[:2]).annotation_sha256.nunique().eq(1).all()
    paths=np.load(HERE/f'{tag}_{b}.npz')
    old=np.load(HERE/f'scale_{b}.npz')
    for m,k in parents.items():np.testing.assert_array_equal(paths[m],old[f'{k}_{radii[b]}'])
    for m in t.method.unique():
        ids=paths[m]
        assert len(np.unique(ids))==len(ids)==2000 and ids.min()>=0 and ids.max()<(57847 if b=='imagenet50' else 45000)
        base=paths[methods.get(m,m)]
        d=t[t.method.eq(m)]
        assert d.groupby('budget').size().eq(len(conditions)).all()
        for n,g in d.groupby('budget'):
            assert g.changed.eq(len(np.setdiff1d(ids[:n],base[:n]))).all()
    return t

def report(tag='direction',methods=METHODS,parents=PARENTS,radii=FIXED):
    chunks=[]
    for b in FIXED:
        if tag=='direction_anchor' and radii[b]==FIXED[b]:
            df=check('direction',b,METHODS,PARENTS)
            chunks.append(df[df.method.isin([*methods,*parents])])
        else:chunks.append(check(tag,b,methods,parents,radii))
    raw=pd.concat(chunks,ignore_index=True)
    w=raw.pivot(index=KEY,columns='method',values='one_nn')
    assert len(w)==980 and w.notna().all().all()
    q=controls().merge(w,on=KEY,validate='one_to_one')
    assert len(q)==980
    np.testing.assert_allclose(q['pc'],q.plain if tag=='direction_anchor' else q.fine_pc,atol=1e-6)
    rows=[]
    for (b,c),part in q[q.budget.le(1400)].groupby(KEY[:2]):
        assert len(part)==14
        for m in w.columns:
            for r in [*parents,'maxherding','uherding','npc','best3','all','combined']:
                d=(part[m]-part[r]).round(6)
                assert d.notna().all()
                rows.append(dict(bank=b,condition=c,method=m,reference=r,wins=d.gt(0).sum(),
                                 ties=d.eq(0).sum(),mean_pp=d.mean(),min_pp=d.min()))
    scores=pd.DataFrame(rows)
    raw.to_csv(HERE/f'{tag}_raw.csv',index=False,float_format='%.7f')
    scores.to_csv(HERE/f'{tag}_scores.csv',index=False,float_format='%.7f')
    for r in ['best3','combined']:
        part=scores[scores.reference.eq(r)&scores.condition.eq('clean')].copy()
        part['cell']=[f'{w}/{m:+.2f}' for w,m in zip(part.wins,part.mean_pp)]
        print(r,part.pivot(index='method',columns='bank',values='cell').to_string())

def original():
    from direction_anchor import METHODS as m, OLD, RADII
    report('direction_anchor',m,OLD,RADII)

if __name__=='__main__':
    report()
    original()
