"""Use the same acquisition memberships for 1NN and MLP, including both U controls."""
import sys
import numpy as np
import pandas as pd
from endpoint_noise import (HERE,BANKS,KEY,PAIR,HUMAN,RATES,CONTROLS,STEPS,CENTER,
                            parse_args,inputs,cases,order,sha,pilot,comparisons)


def read(stem):
    return pd.read_csv(HERE/(stem+'.csv'))


def history(b,c,e,v,trial=CENTER):
    if c==HUMAN:return trial.study.history(b,c,trial.method)[:1400]
    assert c in RATES
    a=np.load(HERE/f'{trial.stem}_{b}_{c}.npz')['ids']
    t=read(trial.stem+'_lock')
    pins=t[t.bank.eq(b)&t.condition.eq(c)]
    assert len(pins)==13 and pins.order_digest.eq(sha(a)).all()
    for r in pins.itertuples():
        ix=a[:r.budget]
        assert pilot.membership(e[ix],v[ix])==r.membership_key
    return a


def collect(b,trial=CENTER):
    x,test,truth,e,y,_,_,_,_,ann=inputs(b)
    assert b=='imagenet50' or HUMAN in y
    rows=[]
    for c in cases(b):
        parent=order(b,c,'calibrated',e,y[c])
        a=history(b,c,e,y[c],trial)
        np.testing.assert_array_equal(parent[:trial.prefix],a[:trial.prefix])
        sim=test@x[a].T
        for n in range(100,1401,100):
            ids=a[:n]
            pred=y[c][ids[sim[:,:n].argmax(1)]]
            rows.append(dict(bank=b,condition=c,budget=n,seed=0,method=trial.method,
                             membership_key=pilot.membership(e[ids],y[c][ids]),
                             annotation_sha256=ann[c][1],one_nn=100*np.mean(pred==truth),
                             changed=len(np.setdiff1d(ids,parent[:n]))))
    return rows


def summarize(t,metric,trial=CENTER):
    stem='trials' if metric=='one_nn' else 'mlp'
    original=read('noisy_share_'+stem)
    combined=pd.concat([original,t],ignore_index=True)
    assert combined.groupby(KEY[:2]).annotation_sha256.nunique().eq(1).all()
    w=combined.pivot(index=KEY,columns='method',values=metric)
    w['originals']=w[CONTROLS].max(axis=1,skipna=False)
    refs=['originals','calibrated',*CONTROLS]
    if metric=='one_nn':
        arc=read('noisy_share_audit').set_index(KEY)
        w['originals']=np.maximum(w.originals,arc.one_nn_archive.reindex(w.index))
        q=comparisons().set_index(KEY).loc[w.index]
        np.testing.assert_allclose(q.originals,w.originals,atol=1e-6)
        w['npc']=q.npc
        w['with_npc']=np.maximum(w.npc,w.originals)
        w[['npc']].reset_index().to_csv(HERE/f'{trial.stem}_npc.csv',index=False,float_format='%.7f')
        refs+=['npc','with_npc']
    assert w.notna().all().all() and len(w)==len(t)
    rows=[]
    for (b,c),a in w.groupby(level=KEY[:2]):
        for m in refs:
            d=(a[trial.method]-a[m]).round(6)
            rows.append(dict(bank=b,condition=c,method=trial.method,reference=m,metric=metric,
                             n=len(d),wins=d.gt(0).sum(),ties=d.eq(0).sum(),mean_pp=d.mean()))
    s=pd.DataFrame(rows)
    s.to_csv(HERE/f'{trial.stem}_{metric}_summary.csv',index=False,float_format='%.7f')
    print(s.query("reference in ['calibrated','originals','with_npc']").pivot(
          index=['bank','condition'],columns='reference',values=['wins','mean_pp']).round(3))


def score(trial=CENTER):
    t=pd.DataFrame([r for b in BANKS for r in collect(b,trial)])
    assert len(t)==112 and t.changed.between(0,(t.budget-trial.prefix).clip(lower=0)).all()
    check=t.merge(read(trial.study.__name__+'_trials'),on=PAIR,validate='one_to_one')
    assert len(check)==28 and check.condition.eq(HUMAN).all()
    np.testing.assert_allclose(check.one_nn_x,check.one_nn_y,atol=1.e-6)
    t.to_csv(HERE/f'{trial.stem}_trials.csv',index=False,float_format='%.7f')
    summarize(t,'one_nn',trial)


def fit(b,trial=CENTER):
    import local_check
    local_check.torch.set_num_threads(1)
    t=read(trial.stem+'_trials')
    same=[k for k in PAIR if k!='method']
    if b!='imagenet50':
        prior=read(trial.study.__name__+'_mlp')
        v=prior[prior.bank.eq(b)&prior.condition.eq(HUMAN)&prior.method.eq(trial.method)&prior.budget.isin(STEPS)]
        join=t.merge(v,on=PAIR,validate='one_to_one')
        assert len(join)==3
        file=HERE/b/'human_cpu'/f'{HUMAN}_{trial.stem}.csv'
        if not file.exists():
            file.parent.mkdir(parents=True,exist_ok=True)
            v.assign(method=trial.stem)[[*same,'method','cpu_mlp']].to_csv(file,index=False)
    index=t.set_index(KEY)
    paths={}
    def choose(bank,c,tag,n,e,v):
        if c not in paths:paths[c]=history(bank,c,e,v,trial)
        ids=paths[c][:n]
        assert pilot.membership(e[ids],v[ids])==index.loc[(bank,c,n),'membership_key']
        return ids
    local_check.run(b,cases(b),[trial.stem],STEPS,external=choose)


def report(trial=CENTER):
    raw=pd.concat([pd.read_csv(HERE/b/'human_cpu'/f'{c}_{trial.stem}.csv')
                   for b in BANKS for c in cases(b)]).assign(method=trial.method)
    t=read(trial.stem+'_trials').merge(raw[PAIR+['cpu_mlp']],on=PAIR,validate='one_to_one')
    assert len(t)==len(raw)==24 and t.budget.isin(STEPS).all() and t.cpu_mlp.between(0,100).all()
    check=t.merge(read(trial.study.__name__+'_mlp'),on=PAIR,validate='one_to_one')
    assert len(check)==6
    np.testing.assert_allclose(check.cpu_mlp_x,check.cpu_mlp_y,atol=1e-6)
    t.to_csv(HERE/f'{trial.stem}_mlp.csv',index=False,float_format='%.7f')
    summarize(t,'cpu_mlp',trial)


if __name__=='__main__':
    trial,args=parse_args(sys.argv[1:])
    if args==['score']:score(trial)
    elif args==['mlp']:report(trial)
    else:fit(*args,trial=trial)
