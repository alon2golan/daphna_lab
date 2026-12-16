"""Check every stored repeat against its own full noise vector and exact geometric controls."""
import sys
import numpy as np
import pandas as pd
from available_repeat import (HERE, BANKS, inputs, pilot, BASE, ARMS, DRAWS, EXTRA, CACHE,
                              U, locations, npc_history, plans, condition, RADII)
from available_score import exactly
from peer_diversity import KEY, PAIR, sha

PRIMARY=[*BASE,*ARMS]
GEOMETRY=['probcover','plain','fine_pc','maxherding']


def freeze(b):
    saved=np.load(HERE/f'available_repeat_{b}.npz')
    start=np.load(HERE/f'peer_diversity_{b}.npz')['instantf'][:100]
    base=np.load(HERE/f'ball_repair_{b}.npz')['pc_unit'][:100]
    rows=[]
    for d,c in plans(b):
        for m in PRIMARY:
            a=saved[f'{d}_{c}_{m}']
            assert len(np.unique(a))==len(a)==2000
            np.testing.assert_array_equal(a[:100],start if m in ARMS else base)
            rows.append(dict(bank=b,draw=d,condition=c,method=m,order_digest=sha(a)))
    assert len(rows)==len(saved.files)
    exactly(f'repeat_lock_{b}.csv',pd.DataFrame(rows).to_csv(index=False).encode())


def run(b):
    freeze(b)
    x,test,truth,e,y,_,_,_,_,ann=inputs(b)
    assert b=='imagenet50' or 'cifar100n' in y
    saved=np.load(HERE/f'available_repeat_{b}.npz')
    basis=np.load(HERE/f'ball_repair_{b}.npz')
    old=np.load(HERE/f'scale_{b}.npz')[f'plain_{round(1000*RADII[b])}']
    pc=np.load(pilot.ABL/f'long_grid/orders/{b}/probcover.npz')['ids'][:2000]
    paths=dict(maxherding=basis['mh_unit'],fine_pc=basis['pc_unit'],plain=old,probcover=pc)
    cached={}
    result=[]
    for d,c in plans(b):
        v,digest=condition(b,d,c,y,e,ann)
        selections={m:saved[f'{d}_{c}_{m}'] for m in PRIMARY}
        if d in DRAWS:
            _,orders,history=locations(d,b,c)
            for m in U:
                trial=np.load(CACHE/orders/(m+'.npz'))
                ids=trial['local']
                np.testing.assert_array_equal(trial['known'],v[ids])
                np.testing.assert_array_equal(trial['rows'],e[ids])
                selections[m]=ids
        rows=[]
        def record(m,n,a,owners):
            rows.append(dict(bank=b,draw=d,condition=c,method=m,budget=n,seed=0,
                    annotation_sha256=digest,membership_key=pilot.membership(e[a],v[a]),
                    one_nn=100*np.mean(v[owners]==truth)))
        for m,ids in {**paths,**selections}.items():
            if m not in cached:
                sim=test@x[ids[:1400]].T
                nn={n:ids[sim[:,:n].argmax(axis=1)] for n in range(100,1401,100)}
                if m in paths:cached[m]=nn
            else:nn=cached[m]
            for n,owners in nn.items():record(m,n,ids[:n],owners)
        if d in DRAWS:
            for n,a in npc_history(CACHE/history,v):record('npc',n,a,a[(test@x[a].T).argmax(axis=1)])
            other=pd.read_csv(HERE/'closer_repeats'/b/f'{d}_{c}.csv')
            expected=5*14
        elif d:
            other=pd.read_csv(HERE/f'gap_draws_{b}.csv').query('draw==@d and condition==@c')
            expected=5*14
        else:
            other=pd.concat([pd.read_csv(HERE/f'available_{s}trials.csv') for s in ('','mix_')])
            other=other[other.bank.eq(b)&other.condition.eq(c)]
            expected=5*14
        current=pd.DataFrame(rows)
        fresh=current.merge(other,on=PAIR,validate='one_to_one')
        assert len(fresh)==expected,(b,d,c,len(fresh),expected)
        np.testing.assert_allclose(fresh.one_nn_x,fresh.one_nn_y,atol=1.e-6)
        result.extend(rows)
        print(b,d,c,'matched',flush=True)
    exactly(f'repeat_scores_{b}.csv',pd.DataFrame(result).to_csv(index=False,float_format='%.7f').encode())


def native():
    # For ImageNet50 the long-budget order duplicated the 0.85 sweep. Recover the original too.
    from direction_interval import original
    b='imagenet50'
    x,test,truth,e,y,_,_,_,_,ann=inputs(b)
    ids=original(b,'clean','probcover',e)[:1400]
    previous=np.load(HERE/f'scale_{b}.npz')[f'plain_{round(1000*RADII[b])}'][:1400]
    long=np.load(pilot.ABL/f'long_grid/orders/{b}/probcover.npz')['ids'][:1400]
    np.testing.assert_array_equal(long,previous)
    assert len(np.unique(ids))==1400 and not np.array_equal(long,ids)
    sim=test@x[ids].T
    owners={n:ids[sim[:,:n].argmax(axis=1)] for n in range(100,1401,100)}
    rows=[]
    for d,c in plans(b):
        v,digest=condition(b,d,c,y,e,ann)
        for n,a in owners.items():
            rows.append(dict(bank=b,draw=d,condition=c,method='probcover',budget=n,seed=0,
                    annotation_sha256=digest,membership_key=pilot.membership(e[ids[:n]],v[ids[:n]]),
                    one_nn=100*np.mean(v[a]==truth)))
    exactly('repeat_native.csv',pd.DataFrame(rows).to_csv(index=False,float_format='%.7f').encode())


def aggregate():
    t=pd.concat([pd.read_csv(HERE/f'available_repeat_scores_{b}.csv') for b in BANKS])
    assert len(t)==(24*11+36*8+2*8)*14
    corrected=pd.read_csv(HERE/'available_repeat_native.csv')
    replace=t.bank.eq('imagenet50')&t.method.eq('probcover')
    assert replace.sum()==len(corrected)==280
    t=pd.concat([t[~replace],corrected],ignore_index=True)
    assert t.groupby(['draw','bank','condition']).annotation_sha256.nunique().eq(1).all()
    q=t.pivot(index=['draw',*KEY],columns='method',values='one_nn').reset_index()
    assert q['draw'].isin(DRAWS).equals(q['npc'].notna())
    q['geometry']=q[GEOMETRY].max(axis=1)
    q['originals']=q[['geometry',*U]].max(axis=1,skipna=False)
    q['with_npc']=q[['originals','npc']].max(axis=1,skipna=False)
    # Descriptive pooling of all draws with the full panel, including the exploratory one.
    from noise_report import controls
    t=pd.concat([pd.read_csv(HERE/f'available_{s}trials.csv') for s in ('','mix_')])
    original=t[t.bank.isin(BANKS)&t.condition.isin(['sym20','sym30','sym40','sym50'])&t.budget.le(1400)]
    a=original[original.method.isin(PRIMARY)].pivot(index=KEY,columns='method',values='one_nn').reset_index()
    a=a.merge(controls()[KEY+GEOMETRY+['npc','uherding','published']],on=KEY,validate='one_to_one')
    assert len(a)==168 and a.notna().all().all()
    a['geometry']=a[GEOMETRY].max(axis=1)
    a['originals']=a[['geometry','uherding','published']].max(axis=1)
    a['with_npc']=a[['originals','npc']].max(axis=1)
    q=pd.concat([q,a.assign(draw=-1)],ignore_index=True)
    rows=[]
    for panel,draws,refs in [('Two archived draws',DRAWS,['geometry','originals','with_npc']),
                             ('All three incl. original',[-1,*DRAWS],['geometry','originals','with_npc']),
                             ('Three other draws',EXTRA,['geometry']),('Fixed human',[0],['geometry'])]:
        t=q[q.draw.isin(draws)]
        for m in PRIMARY:
            for r in [*refs,*BASE,'mix_disagreement']:
                if m==r:continue
                delta=t.assign(delta=(t[m]-t[r]).round(6))
                assert delta.delta.notna().all()
                for (b,c),g in delta.groupby(KEY[:2]):
                    d=g.pivot(index='budget',columns='draw',values='delta')
                    assert d.shape==(14,len(draws)) and d.notna().all().all()
                    a=d.mean(axis=1).round(6)
                    rows.append(dict(panel=panel,method=m,reference=r,bank=b,condition=c,
                        n=14,wins=(a>0).sum(),ties=(a==0).sum(),mean_pp=a.mean(),
                        min_draw=d.mean().min(),max_draw=d.mean().max()))
    out=pd.DataFrame(rows)
    out.to_csv(HERE/'available_repeat_summary.csv',index=False,float_format='%.7f')
    print(out.groupby(['panel','method','reference']).agg(w=('wins','sum'),n=('n','sum'),
          pp=('mean_pp','mean')).round(3).unstack().to_string())


if __name__=='__main__':
    if sys.argv[1]=='report':
        native()
        aggregate()
    else:run(sys.argv[1])
