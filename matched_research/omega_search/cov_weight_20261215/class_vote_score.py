"""Only evaluate label orders whose full image IDs and observation hashes were locked."""
import sys
import numpy as np
import pandas as pd
from class_votes import HERE,inputs,sha,pilot,STEPS,FIXED,VOLUME
from noise_report import controls,KEY

def run(b,phase):
    x,test,truth,eligible,y,_,_,_,_,ann=inputs(b)
    assert b=='imagenet50' or 'cifar100n' in y
    pins=pd.read_csv(HERE/f'cv_{phase}_lock.csv')
    orders=np.load(HERE/f'cv_{phase}_{b}.npz')
    rows=[]
    previous=pd.read_csv(HERE/f'mix_scores_{b}.csv').query('geometry=="average3"').set_index(['condition','budget','method'])
    for r in pins[pins.bank.eq(b)].itertuples():
        v=y[r.condition]
        assert r.bank==b and r.annotation_sha256==ann[r.condition][1] and r.seed==0
        ids=orders[r.condition+'_'+r.method]
        base=orders[r.condition+'_scalar']
        assert len(np.unique(ids))==len(ids)==2000 and sha(ids)==r.order_digest
        np.testing.assert_array_equal(base[:100],ids[:100])
        sim=test@x[ids].T
        for n in STEPS:
            a=ids[:n]
            owner=a[sim[:,:n].argmax(1)]
            key=pilot.membership(eligible[a],v[a])
            score=100*np.mean(v[owner]==truth)
            if r.method in ('scalar','unit') or n==100:
                ref=previous.loc[r.condition,n,'directed' if r.method=='unit' else 'scalar']
                assert key==ref.membership_key and abs(score-ref.one_nn)<1e-6
            rows.append(dict(bank=b,condition=r.condition,method=r.method,budget=n,seed=0,
                membership_key=key,annotation_sha256=r.annotation_sha256,one_nn=score,
                changed=len(np.setdiff1d(a,base[:n]))))
    data=pd.DataFrame(rows)
    data.to_csv(HERE/f'cv_{phase}_scores_{b}.csv',index=False,float_format='%.7f')
    print(b,len(rows),'paired',flush=True)

def report(phases):
    parts=[]
    for phase in phases:
        table=pd.concat([pd.read_csv(HERE/f'cv_{phase}_scores_{b}.csv') for b in FIXED])
        if phase=='volume':
            old=pd.concat(parts)
            checks=table[~table.method.isin(VOLUME)]
            assert len(checks)==len(old.merge(checks,validate='one_to_one'))==360
            table=table[table.method.isin(VOLUME)]
        parts.append(table)
    raw=pd.concat(parts,ignore_index=True)
    assert raw.seed.eq(0).all() and not raw.duplicated(KEY+['method']).any() and raw.one_nn.between(0,100).all()
    reference=controls()
    pc=pd.read_csv(HERE/'mix_raw.csv').query('geometry=="average3" and method=="binary"')
    reference=reference.merge(pc[KEY+['one_nn','annotation_sha256']].rename(columns={'one_nn':'mix_pc'}),on=KEY,validate='one_to_one')
    assert len(reference)==980 and len(raw)==len(raw.merge(reference[KEY+['annotation_sha256']],on=KEY+['annotation_sha256'],validate='many_to_one'))
    reference['originals']=reference[['published','best3']].max(axis=1)
    reference['matched']=reference[['mix_pc','originals']].max(axis=1)
    refcols=['maxherding','uherding','fine_pc','originals','matched','npc','combined','unit','scalar']
    stats=[]
    w=raw.pivot(index=KEY,columns='method',values='one_nn')
    data=reference[KEY+refcols[:-2]].merge(w,on=KEY,validate='one_to_one')
    for (b,c),group in data.groupby(KEY[:2]):
        assert len(group)==20
        t=group[group.budget.le(1400)]
        for m in [col for col in w if col not in ('scalar','unit') and t[col].notna().any()]:
            for r in refcols:
                d=(t[m]-t[r]).round(6)
                assert len(d)==14 and d.notna().all()
                stats.append(dict(bank=b,condition=c,method=m,reference=r,mean_pp=d.mean(),wins=d.gt(0).sum(),ties=d.eq(0).sum()))
    s=pd.DataFrame(stats)
    raw.to_csv(HERE/'cv_trials.csv',index=False,float_format='%.7f')
    s.to_csv(HERE/'cv_summary.csv',index=False,float_format='%.7f')
    a=s.query('condition=="clean" and reference in ("originals","scalar","matched")')
    print(a.assign(display=[f'{i}/{v:+.2f}' for i,v in zip(a.wins,a.mean_pp)]).pivot(index=['method','reference'],columns='bank',values='display').to_string())
if __name__=='__main__':
    phase=sys.argv[1]
    if phase=='report':report(sys.argv[2:])
    else:
        for b in sys.argv[2:]:run(b,phase)
