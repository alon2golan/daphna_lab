"""Evaluate after ordering. Reuse exact same heads and combine both U-Herding controls."""
import sys
import pandas as pd
import numpy as np

import scarce
import class_pair
import resolved
import endpoint
import temporal
import class_rank
import pair_mix
import rank_source
from scarce import HERE,inputs,pilot,control,BANKS,cases
from grid_validation import validation
from class_report import KEY,stats
from consensus_cpu import STEPS,PAIR
from consensus_score import one_nn as original_nn
from vote_report import add_radius


def load(name):
    return pd.read_csv(HERE/(name+'.csv'))


def reference(study):
    return study.PARENT if study in (pair_mix,rank_source) else 'calibrated'


def evaluate(b,study):
    x,test,truth,eligible,y,_,_,_,_,ann=inputs(b)
    val,valid=validation(b,eligible)
    queries=np.vstack([test,val])
    assert b=='imagenet50' or 'cifar100n' in y
    pin=load(study.__name__+'_lock').set_index(['bank','condition','method','budget'])
    rows=[]
    for c in cases(b):
        ref=reference(study)
        parent=control(b,c,ref) if ref=='calibrated' else study.history(b,c,ref)
        for m in [ref,*study.RULES]:
            a=parent if m==ref else study.history(b,c,m)
            np.testing.assert_array_equal(a[:100],parent[:100])
            sim=queries@x[a].T
            for n in range(100,2001,100):
                ids=a[:n]
                key=pilot.membership(eligible[ids],y[c][ids])
                if m!=ref and n<2000:
                    p=pin.loc[b,c,m,n]
                    assert key==p.membership_key and ann[c][1]==p.annotation_sha256
                pred=y[c][ids[sim[:,:n].argmax(1)]]
                rows.append(dict(bank=b,condition=c,budget=n,method=m,seed=0,annotation_sha256=ann[c][1],
                                  membership_key=key,one_nn=100*np.mean(pred[:len(test)]==truth),
                                  validation=100*np.mean(pred[len(test):]==valid),
                                  changed=len(np.setdiff1d(ids,parent[:n]))))
    return rows


def submit(study):
    t=pd.DataFrame([r for b in BANKS for r in evaluate(b,study)])
    assert len(t)==300 and t.groupby(KEY[:2]).annotation_sha256.nunique().eq(1).all()
    assert t.changed.between(0,t.budget-100).all()
    archive={pair_mix:'vote_online',rank_source:'class_rank_trials'}.get(study,'consensus_trials')
    replay=t.merge(load(archive),on=PAIR,validate='one_to_one')
    assert len(replay)==100
    np.testing.assert_allclose(replay.one_nn_x,replay.one_nn_y,atol=1e-6)
    t.to_csv(HERE/f'{study.__name__}_trials.csv',index=False,float_format='%.7f')
    for metric in ['validation','one_nn']:
        do(t,metric,study)


def do(t,metric,study):
    u=t.pivot(index=KEY,columns='method',values=metric).reset_index()
    ref=reference(study)
    refs=[ref,*study.RULES]
    if metric!='validation':
        refs+=['originals','maxherding','uherding','published','fine_pc','positive','now3','consensus','poisson','live_product']
        if metric=='one_nn':
            old=original_nn()
            refs+=['with_npc','extended','budget_oracle','npc']
        else:
            old=load('consensus_readouts').pivot(index=KEY,columns='method',values='cpu_mlp').reset_index()
            old['originals']=old[['maxherding','uherding','published','pc','fine_pc']].max(axis=1)
            old=add_radius(old,'cpu_mlp')
        poisson=load('cover_chance_mlp') if metric=='cpu_mlp' else load('cover_chance_trials').query(
                                    "kernel=='shared' and method=='poisson'")
        old=old.merge(poisson[KEY+[metric]].rename(columns={metric:'poisson'}),on=KEY,validate='one_to_one')
        if study is rank_source:
            source=load('class_rank_mlp' if metric=='cpu_mlp' else 'class_rank_trials')
            other=source[source.method.eq(ref)]
            old=old.merge(other[KEY+[metric]].rename(columns={metric:ref}),on=KEY,validate='one_to_one')
            refs.append('calibrated')
        columns=[ref,*refs[1+len(study.RULES):]]
        q=u.merge(old[KEY+columns],on=KEY,validate='one_to_one',suffixes=('','_old'))
        assert len(q)==len(u)
        if ref in u:
            np.testing.assert_allclose(q[ref],q[ref+'_old'],atol=1e-6)
        u=q
    s=pd.DataFrame(stats(u,metric,study.RULES,refs,[1400] if metric=='cpu_mlp' else [1400,2000]))
    s.to_csv(HERE/f'{study.__name__}_{metric}_summary.csv',index=False,float_format='%.7f')
    a=s[s.limit.eq(1400)&s.reference.isin(['originals',ref,'now3' if study is pair_mix else 'consensus'])]
    print(metric,a[a.condition.eq('clean')].pivot(index=['bank','method'],columns='reference',
                                 values=['wins','mean_pp']).round(3).to_string())
    print(a.groupby(['condition','method','reference']).agg({'wins':'sum','mean_pp':'mean'}).unstack().round(3).to_string())


def fit(b,m,shard,total,study):
    import local_check
    local_check.torch.set_num_threads(1)
    a={c:study.history(b,c,m) for c in cases(b)}
    local_check.run(b,cases(b),[f'{study.__name__}_{m}_{shard}'],STEPS[shard::total],external=lambda bank,c,tag,n,e,v:a[c][:n])


def neural(study):
    parts=[]
    for m in study.RULES:
        t=pd.concat([pd.read_csv(p) for b in BANKS for p in
                     (HERE/b/'human_cpu').glob(f'*_{study.__name__}_{m}_*.csv')],ignore_index=True)
        parts.append(t.assign(method=m))
    trials=load(study.__name__+'_trials')
    t=pd.concat(parts,ignore_index=True)
    u=t.merge(trials[PAIR+['one_nn']],on=PAIR,validate='one_to_one')
    assert len(u)==len(t)==140 and u.cpu_mlp.between(0,100).all()
    assert u.groupby(KEY[:2]).annotation_sha256.nunique().eq(1).all()
    ref=reference(study)
    old=load('class_rank_mlp' if study is rank_source else 'consensus_readouts').query('method==@ref')
    first=u[u.budget.eq(100)].merge(old,on=KEY+['membership_key','seed','annotation_sha256'],validate='many_to_one')
    assert len(first)==10
    np.testing.assert_allclose(first.cpu_mlp_x,first.cpu_mlp_y,rtol=0,atol=1e-10)
    u.to_csv(HERE/f'{study.__name__}_mlp.csv',index=False,float_format='%.7f')
    do(u,'cpu_mlp',study)


if __name__=='__main__':
    args=sys.argv[1:]
    study={'class_pair':class_pair,'resolved':resolved,'endpoint':endpoint,'temporal':temporal,'class_rank':class_rank,'pair_mix':pair_mix,'rank_source':rank_source}.get(args[0],scarce)
    if study is not scarce:args=args[1:]
    if args[0]=='score':submit(study)
    elif args[0]=='mlp':neural(study)
    else:fit(args[0],args[1],*map(int,args[2:]),study)
