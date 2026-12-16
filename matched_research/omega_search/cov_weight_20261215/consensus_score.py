"""Score locked trajectories, recompute paper controls and audit earlier selectors under both heads."""
import sys
import numpy as np
import pandas as pd

from consensus import HERE,BANKS,METHODS,cases,inputs,pilot,STORE
from consensus_cpu import reference,published,history,KEY,PAIR,STEPS
from class_report import stats,comparisons
from vote_report import add_radius

BASE=['now3','live_product','times','positive','instantf']
PAPER=['maxherding','uherding','published','fine_pc','pc','pc65']
REFS=['originals','cpu_previous','published','maxherding','uherding','fine_pc','pc','pc65','now3',
      'times','live_product','positive','instantf','calibrated']


def load(name):
    return pd.read_csv(HERE/(name+'.csv'))


def evaluate(b,pins):
    x,test,truth,eligible,y,_,_,_,_,ann=inputs(b)
    assert b=='imagenet50' or 'cifar100n' in y
    base=np.load(HERE/f'immediate_orders_{b}.npz')['now3_scalar']
    baseline=reference(b).set_index(['condition','budget'])
    rows=[]
    for c in cases(b):
        other=np.load(HERE/f'supported_orders_{b}.npz')[c+'_live_product']
        paths={m:history(b,c,m) for m in METHODS}
        paths['published']=published(b,c,eligible,y[c])
        for m,a in paths.items():
            if m!='published':
                np.testing.assert_array_equal(base[:100],a[:100])
            sim=test@x[a].T
            for n in range(100,len(a)+1,100):
                ids=a[:n]
                v=y[c]
                key=pilot.membership(eligible[ids],v[ids])
                pred=v[ids[sim[:,:n].argmax(1)]]
                acc=100*np.mean(pred==truth)
                if m=='published':
                    r=baseline.loc[c,n]
                    assert abs(r.one_nn-acc)<1e-6 and key==r.membership_key
                elif n<2000:
                    r=pins.loc[b,c,m,n]
                    assert key==r.membership_key and ann[c][1]==r.annotation_sha256
                    with np.load(STORE/b/(key+'.npz')) as audit:
                        np.testing.assert_array_equal(audit['ids'],ids)
                        np.testing.assert_array_equal(audit['observed'],v[ids])
                        assert abs(audit['temp']-r.temperature)<1e-7
                rows.append(dict(bank=b,condition=c,budget=n,method=m,seed=0,annotation_sha256=ann[c][1],
                       membership_key=key,one_nn=acc,vs_immediate=len(np.setdiff1d(ids,base[:n])),
                       vs_votes=len(np.setdiff1d(ids,other[:n])),
                       vs_calibrated=len(np.setdiff1d(ids,paths['calibrated'][:n]))))
    return rows


def run():
    pins=load('consensus_lock').set_index(['bank','condition','method','budget'])
    t=pd.DataFrame([r for b in BANKS for r in evaluate(b,pins)])
    assert len(t)==270 and t.groupby(KEY[:2]).annotation_sha256.nunique().eq(1).all()
    assert not t.duplicated(KEY+['method']).any()
    t.to_csv(HERE/'consensus_trials.csv',index=False,float_format='%.7f')
    q=one_nn()
    refs=[r for r in REFS if r in q]+['npc','with_npc','extended','budget_oracle']
    table=pd.DataFrame(stats(q,'1NN',METHODS,refs,[1400,2000]))
    table.to_csv(HERE/'consensus_summary.csv',index=False,float_format='%.7f')
    show(table)


def one_nn():
    t=load('consensus_trials')
    compare=comparisons()
    compare=compare[compare.bank.isin(BANKS)&compare.condition.isin(['clean','cifar100n'])]
    cols=['maxherding','uherding','published','fine_pc','npc','originals','with_npc','extended','budget_oracle','now3']
    q=compare[KEY+cols].copy()
    for name,methods in [('consensus_trials',METHODS),('evidence_blend_trials',['times']),
                         ('supported_trials',['live_product']),('angular_trials',['positive']),('vote_online',['instantf'])]:
        s=load(name)
        s=s[s.method.isin(methods)].pivot(index=KEY,columns='method',values='one_nn')
        q=q.merge(s.reset_index(),on=KEY,validate='one_to_one')
    assert len(q)==100
    same=q.merge(t[t.method.eq('published')],on=KEY,validate='one_to_one')
    np.testing.assert_allclose(same.published,same.one_nn,atol=1e-6)
    q=add_radius(q,'one_nn')
    return q


def heads():
    parts=[]
    for name,keys in [('evidence_blend',['maxherding','uherding','fine_pc','pc','scalar','mix_ball','mix_unit',
                                      'now3','times','leading','lead']),
                      ('immediate',['now1','directed','directed_scalar']),('vote_online',['instantf']),
                      ('evidence',['feature']),('vote',['keepnn','conflict','onlyf']),('angular',['angular','positive']),
                      ('supported',['live_product']),('consensus',['published',*METHODS])]:
        d=load(name+'_mlp')
        d=d[d.bank.isin(BANKS)&d.condition.isin(['clean','cifar100n'])&d.method.isin(keys)&d.budget.le(1400)]
        assert len(d)==70*len(keys) and set(keys)==set(d.method)
        parts.append(d[PAIR+['one_nn','cpu_mlp']])
    t=pd.concat(parts,ignore_index=True)
    assert t.seed.eq(0).all() and t.groupby(KEY[:2]).annotation_sha256.nunique().eq(1).all()
    assert not t.duplicated(KEY+['method']).any()
    match=t.merge(load('consensus_trials'),on=PAIR,validate='one_to_one')
    assert len(match)==210
    np.testing.assert_allclose(match.one_nn_x,match.one_nn_y,atol=1e-6)
    initial=t[t.budget.eq(100)&t.method.isin(['now3','live_product',*METHODS])]
    assert initial.groupby(KEY).membership_key.nunique().eq(1).all()
    assert initial.groupby(KEY).cpu_mlp.nunique().eq(1).all()
    return t


def neural():
    t=heads()
    assert len(t)==1750
    t.to_csv(HERE/'consensus_readouts.csv',index=False,float_format='%.7f')
    res=[]
    for head,metric in [('MLP','cpu_mlp'),('1NN','one_nn')]:
        u=t.pivot(index=KEY,columns='method',values=metric).reset_index()
        u['originals']=u[['maxherding','uherding','pc','fine_pc']].max(axis=1)
        pc65=load('vote_pc65').dropna(subset=[metric])
        u=u.merge(pc65[KEY+[metric]].rename(columns={metric:'pc65'}),on=KEY,how='left',validate='one_to_one')
        assert u.pc65.notna().eq(u.bank.eq('byol')).all()
        u['originals']=u[['originals','pc65']].max(axis=1)
        u['cpu_previous']=u.originals
        u['originals']=u[['originals','published']].max(axis=1)
        if head=='1NN':
            q=one_nn()
            ck=u.merge(q,on=KEY,validate='one_to_one')
            for key in ['originals','published','maxherding','uherding','fine_pc',*BASE,*METHODS]:
                np.testing.assert_allclose(ck[key+'_x'],ck[key+'_y'],atol=1e-6)
        methods=[m for m in t.method.unique() if m not in PAPER]
        res.extend(stats(u,head,methods,REFS,[1400]))
    report=pd.DataFrame(res)
    report.to_csv(HERE/'consensus_audit.csv',index=False,float_format='%.7f')
    show(report[report.metric.eq('MLP')&report.method.isin(METHODS)])
    totals=report[(report.condition=='clean')&(report.reference=='originals')]
    print(totals.groupby(['method','metric']).agg({'wins':'sum','mean_pp':'mean'}).unstack().round(3))


def show(q):
    part=q[q.condition.eq('clean')&q.limit.eq(1400)&q.reference.isin(['originals','now3','live_product','calibrated'])]
    print(part.pivot(index=['bank','method'],columns='reference',values=['wins','mean_pp']).round(3).to_string())


if __name__=='__main__':
    for act in sys.argv[1:]:
        if act=='score':run()
        elif act=='neural':neural()
        else:raise ValueError(act)
