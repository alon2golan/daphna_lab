"""Check membership for every prediction. Lock the validation winner before test scoring."""
import sys
import numpy as np
import pandas as pd
from margin_shape import HERE, BANKS, cases, ARMS, BASE, lock, sha, pilot, history, inputs
from consensus import STORE
from consensus_score import one_nn
from peer_diversity import PAIR,KEY,stats
from grid_validation import validation

STEPS=list(range(100,1401,100))
METHODS=[BASE,*ARMS]


def immutable(name,data):
    p=HERE/f'margin_shape_{name}'
    if p.exists():assert p.read_bytes()==data
    else:p.write_bytes(data)


def evaluate(b,pins,valid):
    x,test,truth,e,y,_,_,_,_,ann=inputs(b)
    assert b=='imagenet50' or 'cifar100n' in y
    if valid:test,truth=validation(b,e)
    rows=[]
    for c in cases(b):
        v=y[c]
        parent=history(b,c,BASE)
        for m in METHODS:
            a=history(b,c,m)
            sim=test@x[a].T
            for n in STEPS if valid else range(100,2001,100):
                ids=a[:n]
                key=pilot.membership(e[ids],v[ids])
                if n<2000:
                    r=pins.loc[(b,c,m,n)]
                    assert key==r.membership_key and r.annotation_sha256==ann[c][1]
                    assert sha(a)==r.order_digest
                    cache=STORE/b/(key+'.npz')
                    if cache.exists():
                        with np.load(cache) as verify:
                            np.testing.assert_array_equal(ids,verify['ids'])
                            np.testing.assert_array_equal(v[ids],verify['observed'])
                rows.append(dict(bank=b,condition=c,budget=n,method=m,seed=0,membership_key=key,
                    annotation_sha256=ann[c][1],one_nn=100*np.mean(v[ids[sim[:,:n].argmax(1)]]==truth),
                    changed=len(np.setdiff1d(ids,parent[:n]))))
    return rows


def choose(t):
    g=t[t.condition.eq('clean')].pivot(index=KEY,columns='method',values='one_nn')
    assert len(g)==42 and g.notna().all().all()
    gain=g[ARMS].sub(g[BASE],axis=0).groupby(level=0).mean()
    return min(ARMS,key=lambda m:(-gain[m].min(),-gain[m].mean())),gain


def winner():
    name,gain=choose(pd.read_csv(HERE/'margin_shape_validation.csv'))
    assert name==(HERE/'margin_shape_choice.txt').read_text().strip()
    return name


def run(valid):
    lock()
    if not valid:winner()
    pins=pd.read_csv(HERE/'margin_shape_lock.csv').set_index(['bank','condition','method','budget'])
    t=pd.DataFrame([r for b in BANKS for r in evaluate(b,pins,valid)])
    assert len(t)==(210 if valid else 300) and t.changed.between(0,t.budget-100).all()
    blob=t.to_csv(index=False,float_format='%.7f').encode()
    if valid:
        immutable('validation.csv',blob)
        name,gain=choose(pd.read_csv(HERE/'margin_shape_validation.csv'))
        immutable('choice.txt',(name+'\n').encode())
        print(gain.round(3),name)
        return
    val=pd.read_csv(HERE/'margin_shape_validation.csv')
    assert len(t.merge(val,on=PAIR,validate='one_to_one'))==210
    old=pd.read_csv(HERE/'consensus_trials.csv')
    check=t.merge(old,on=PAIR,validate='one_to_one')
    assert len(check)==100
    np.testing.assert_allclose(check.one_nn_x,check.one_nn_y,atol=1.e-6)
    immutable('trials.csv',blob)
    g=t[t.method.isin(ARMS)].pivot(index=KEY,columns='method',values='one_nn').reset_index()
    q=g.merge(one_nn(),on=KEY,validate='one_to_one')
    assert len(q)==100
    refs=['originals','maxherding','fine_pc','uherding','published',BASE,'calibrated','now3','with_npc','extended','budget_oracle']
    r=pd.DataFrame(stats(q,'1NN',ARMS,refs,[1400,2000]))
    r.to_csv(HERE/'margin_shape_summary.csv',index=False,float_format='%.7f')
    print(r.query("limit==1400 and reference in ['originals','consensus']").pivot(
        index=['condition','bank','method'],columns='reference',values=['wins','mean_pp']).round(3).to_string())


def fit(b,i,total):
    import local_check
    local_check.torch.set_num_threads(1)
    m=winner()
    assert 0<=i<total
    def select(bank,c,name,n,e,v):
        ids=history(bank,c,m)[:n]
        t=pd.read_csv(HERE/'margin_shape_validation.csv').set_index(['bank','condition','method','budget'])
        assert pilot.membership(e[ids],v[ids])==t.loc[(b,c,m,n),'membership_key']
        return ids
    local_check.run(b,cases(b),[f'margin_shape_{m}_{i}'],STEPS[i::total],external=select)


def report():
    m=winner()
    t=pd.read_csv(HERE/'margin_shape_trials.csv')
    raw=[]
    for b in BANKS:
        for c in cases(b):
            for i in range(2):
                f=pd.read_csv(HERE/b/f'human_cpu/{c}_margin_shape_{m}_{i}.csv')
                assert sorted(f.budget)==STEPS[i::2] and f.bank.eq(b).all() and f.condition.eq(c).all()
                raw.append(f.assign(method=m))
    fits=pd.concat(raw,ignore_index=True).merge(t[PAIR+['one_nn']],on=PAIR,validate='one_to_one')
    assert len(fits)==70
    old=pd.read_csv(HERE/'consensus_readouts.csv')
    prior=old[old.method.eq(BASE)].merge(t,on=PAIR,validate='one_to_one')
    assert len(prior)==70
    all_scores=pd.concat([old,fits])
    assert all_scores.groupby(KEY).annotation_sha256.nunique().eq(1).all()
    q=all_scores.pivot(index=KEY,columns='method',values='cpu_mlp').reset_index()
    q=q.merge(pd.read_csv(HERE/'vote_pc65.csv').dropna(subset=['cpu_mlp'])[KEY+['cpu_mlp']].rename(
           columns={'cpu_mlp':'pc65'}),on=KEY,how='left',validate='one_to_one')
    q['originals']=q[['maxherding','uherding','published','pc','fine_pc','pc65']].max(axis=1)
    assert len(q)==70 and q[m].notna().all()
    np.testing.assert_allclose(q.loc[q.budget.eq(100),m],q.loc[q.budget.eq(100),BASE],atol=1.e-6)
    fits.to_csv(HERE/'margin_shape_mlp.csv',index=False,float_format='%.7f')
    refs=['originals','maxherding','fine_pc','uherding','published',BASE,'calibrated','now3']
    r=pd.DataFrame(stats(q,'MLP',[m],refs,[1400]))
    r.to_csv(HERE/'margin_shape_mlp_summary.csv',index=False,float_format='%.7f')
    print(r[r.reference.isin(['originals',BASE])].round(3).to_string(index=False))


if __name__=='__main__':
    task=sys.argv[1]
    if task=='fit':fit(sys.argv[2],*map(int,sys.argv[3:]))
    elif task=='report':report()
    elif task in ('valid','test'):run(task=='valid')
    else:raise ValueError(task)
