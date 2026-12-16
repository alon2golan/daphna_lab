"""Training validation picks a single shared-kernel rule before scoring."""
import sys
import numpy as np
import pandas as pd
from cover_chance import HERE,pilot,inputs,BANKS,KERNELS,RULES,sha
from angular import validation,cases
from class_report import KEY,comparisons,stats
from transfer_cpu_report import PAIR


def orders(b):
    pins=pd.read_csv(HERE/'cover_chance_lock.csv')
    t=pins[pins.bank.eq(b)]
    with np.load(HERE/f'cover_chance_{b}.npz') as file:
        a={key:file[key] for key in file}
    assert len(a)==len(t)==12
    for row in t.itertuples():
        assert row.order_digest==sha(a[row.kernel+'_'+row.method]) and row.feature_sha256==pilot.metadata(b)['feature_sha256']
    return a


def score(b,valid):
    x,test,truth,eligible,y,_,_,_,z,ann=inputs(b)
    assert b=='imagenet50' or 'cifar100n' in y
    members=orders(b)
    direct=np.load(HERE/f'ball_repair_{b}.npz')
    if valid:test,truth=validation(b,eligible)
    stop=1400 if valid else 2000
    out=[]
    for family in (['shared'] if valid else KERNELS):
        parent=members['shared_positive'] if family=='shared' else direct[family+'_unit']
        for m in RULES:
            ids=members[family+'_'+m]
            sim=test@x[ids[:stop]].T
            for n in range(100,stop+1,100):
                a=ids[:n]
                owner=a[sim[:,:n].argmax(axis=1)]
                d=len(np.setdiff1d(a,parent[:n]))
                for c in cases(b) if valid else y:
                    v=y[c]
                    row=dict(bank=b,condition=c,method=m,kernel=family,budget=n,seed=0,annotation_sha256=ann[c][1],
                             membership_key=pilot.membership(eligible[a],v[a]),one_nn=100*np.mean(v[owner]==truth),changed=d)
                    if valid:
                        sums=np.zeros((z.shape[1],x.shape[1]),x.dtype)
                        np.add.at(sums,v[a],x[a])
                        logits=test@pilot.unit(sums).T
                        logits[:,np.linalg.norm(sums,axis=1)==0]=-np.inf
                        row['prototype']=100*np.mean(logits.argmax(1)==truth)
                    out.append(row)
    return out


def holdout():
    t=pd.DataFrame([r for b in BANKS for r in score(b,True)])
    assert len(t)==280 and t.groupby(KEY[:2]).annotation_sha256.nunique().eq(1).all()
    old=pd.concat([pd.read_csv(HERE/f'angular_validation_{b}.csv') for b in BANKS])
    audit=t.merge(old,on=PAIR,validate='one_to_one')
    assert len(audit)==70
    for col in ['one_nn','prototype']:
        np.testing.assert_allclose(audit[col+'_x'],audit[col+'_y'],atol=1e-6)
    t.to_csv(HERE/'cover_chance_validation.csv',index=False,float_format='%.8f')
    print('Chosen',winner(True))


def winner(show=False):
    t=pd.read_csv(HERE/'cover_chance_validation.csv').query("condition=='clean'")
    assert len(t)==168
    p=t.groupby(['bank','method'])[['one_nn','prototype']].mean().mean(axis=1).unstack()
    delta=p.sub(p.positive,axis=0)
    if show:print(delta.round(3))
    return delta[RULES[1:]].min().idxmax()


def test():
    print('Validation pick',winner())
    t=pd.DataFrame([r for b in BANKS for r in score(b,False)])
    assert len(t)==6960 and t.groupby(KEY[:2]).annotation_sha256.nunique().eq(1).all()
    val=pd.read_csv(HERE/'cover_chance_validation.csv')
    assert len(val.merge(t.query("kernel=='shared'"),on=PAIR,validate='one_to_one'))==280
    angular=pd.read_csv(HERE/'angular_trials.csv')
    audit=t.query("kernel=='shared'").merge(angular,on=PAIR,validate='one_to_one')
    assert len(audit)==580
    np.testing.assert_allclose(audit.one_nn_x,audit.one_nn_y,atol=1e-6)
    direct=pd.read_csv(HERE/'ball_repair_trials.csv')
    for family in ['mh','pc']:
        q=t[t.kernel.eq(family)]
        base=direct[direct.kernel.eq(family)&direct.method.eq('unit')]
        u=q.merge(base,on=KEY+['seed','annotation_sha256'],validate='many_to_one')
        first=u[u.budget.eq(100)]
        assert len(u)==2320 and first.membership_key_x.eq(first.membership_key_y).all()
        assert q.changed.between(0,q.budget-100).all()
    t.to_csv(HERE/'cover_chance_trials.csv',index=False,float_format='%.7f')
    refs=comparisons()
    cols=['originals','with_npc','extended','budget_oracle','now3','maxherding','fine_pc','uherding','published']
    res=[]
    for family in KERNELS:
        u=t[t.kernel.eq(family)].pivot(index=KEY,columns='method',values='one_nn').reset_index()
        q=u.merge(refs[KEY+cols],on=KEY,validate='one_to_one')
        assert len(q)==580
        out=stats(q,'1NN',RULES,[*cols,'positive'],[1400,2000])
        res.extend(dict(r,kernel=family) for r in out)
    s=pd.DataFrame(res)
    s.to_csv(HERE/'cover_chance_summary.csv',index=False,float_format='%.7f')
    print(s.query('limit==1400 and condition=="clean" and reference=="originals"').pivot(
          index=['kernel','method'],columns='bank',values=['wins','mean_pp']).round(3).to_string())


def fit(b,shard,total):
    import local_check
    local_check.torch.set_num_threads(1)
    m=winner()
    a=orders(b)['shared_'+m]
    def prefix(bank,c,name,n,eligible,y):
        assert b==bank
        return a[:n]
    local_check.run(b,cases(b),[f'chance_{m}_{shard}'],list(range(100,1401,100))[shard::total],external=prefix)


def report():
    m=winner()
    fits=pd.concat([pd.read_csv(p) for b in BANKS for p in (HERE/b/'human_cpu').glob(f'*_chance_{m}_*.csv')])
    fits['method']=m
    t=pd.read_csv(HERE/'cover_chance_trials.csv').query("kernel=='shared'")
    net=fits.merge(t[PAIR+['one_nn']],on=PAIR,validate='one_to_one')
    assert len(net)==len(fits)==70 and net.cpu_mlp.between(0,100).all()
    net.to_csv(HERE/'cover_chance_mlp.csv',index=False,float_format='%.7f')
    old=pd.read_csv(HERE/'consensus_readouts.csv')
    q=pd.concat([net,old]).pivot(index=KEY,columns='method',values='cpu_mlp').reset_index()
    from vote_report import add_radius
    q['originals']=q[['maxherding','uherding','fine_pc','published','pc']].max(axis=1)
    q=add_radius(q,'cpu_mlp')
    refs=['positive','originals','now3','maxherding','fine_pc','uherding','published','consensus','instantf']
    s=pd.DataFrame(stats(q,'MLP',[m],refs,[1400]))
    s.to_csv(HERE/'cover_chance_mlp_summary.csv',index=False,float_format='%.7f')
    print(s[s.reference.isin(['originals','positive'])].pivot(index=['condition','bank'],columns='reference',
                                                        values=['wins','mean_pp']).round(3).to_string())


if __name__=='__main__':
    fn=sys.argv[1]
    if fn=='valid':holdout()
    elif fn=='test':test()
    elif fn=='mlp':report()
    else:fit(fn,*map(int,sys.argv[2:]))
