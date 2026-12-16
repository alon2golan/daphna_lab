"""Reproduce every paired checkpoint of the support-weighted vote test."""
import sys
import numpy as np
import pandas as pd
from supported_votes import HERE, BANKS, inputs, order, winner, METHODS, cases, pilot
from evidence_score import paired, SETS
from class_report import stats
from noise_report import KEY
from transfer_cpu_report import PAIR
from vote_report import add_radius


def neural_rules():
    return list(dict.fromkeys(['live_product',winner()]))


def fit(b,shard,total):
    import local_check
    local_check.torch.set_num_threads(1)
    assert 0<=shard<total
    for m in neural_rules():
        def select(bank,condition,name,n,eligible,y):
            return order(b,condition,m)[0][:n]
        local_check.run(b,cases(b),[f'supported_{m}_{shard}'],list(range(100,1401,100))[shard::total],external=select)


def score(extra=False):
    stem="supported_extra" if extra else "supported"
    expected=480 if extra else 200
    rows=[]
    for b in BANKS:
        x,test,truth,eligible,y,_,_,_,_,ann=inputs(b)
        assert b=='imagenet50' or 'cifar100n' in y
        parent=np.load(HERE/f'immediate_orders_{b}.npz')['now3_scalar']
        for c in y:
            if (c in cases(b))==extra:
                continue
            for m in ([winner()] if extra else METHODS):
                a,digest=order(b,c,m)
                assert digest==ann[c][1]
                ref=parent if m=='live_product' else order(b,c,'live_product')[0]
                np.testing.assert_array_equal(a[:100],ref[:100])
                sim=test@x[a].T
                for n in range(100,2001,100):
                    ids=a[:n]
                    owner=ids[sim[:,:n].argmax(1)]
                    rows.append(dict(bank=b,condition=c,budget=n,seed=0,method=m,annotation_sha256=digest,
                         membership_key=pilot.membership(eligible[ids],y[c][ids]),one_nn=100*np.mean(y[c][owner]==truth),
                         vs_parent=len(np.setdiff1d(ids,ref[:n]))))
    t=pd.DataFrame(rows)
    valid=pd.concat([pd.read_csv(HERE/f'supported_validation_{b}.csv') for b in BANKS])
    assert len(t)==expected and len(t.merge(valid,on=PAIR,validate='one_to_one'))==(0 if extra else 140)
    original=pd.concat([pd.read_csv(HERE/f'immediate_scores_{b}.csv').query('geometry=="now3" and method=="scalar"') for b in BANKS])
    joined=t.merge(original,on=KEY+['annotation_sha256','seed'],validate='many_to_one')
    assert len(joined)==expected
    first=joined[joined.budget.eq(100)]
    assert first.membership_key_x.eq(first.membership_key_y).all()
    np.testing.assert_allclose(first.one_nn_x,first.one_nn_y,atol=1e-6)
    t.to_csv(HERE/f'{stem}_trials.csv',index=False,float_format='%.7f')
    q=paired(list(SETS)).merge(t.pivot(index=KEY,columns='method',values='one_nn').reset_index(),on=KEY,validate='one_to_one')
    positive=pd.read_csv(HERE/'angular_trials.csv').query('method=="positive"')
    q=q.merge(positive[KEY+['one_nn']].rename(columns={'one_nn':'positive'}),on=KEY,validate='one_to_one')
    assert len(q)==(480 if extra else 100)
    q=add_radius(q,'one_nn')
    report(q,'1NN',[winner()] if extra else METHODS,['npc','published','with_npc','extended'],[1400,2000],stem)


def neural():
    candidates=neural_rules()
    fits=[]
    for m in candidates:
        obs=pd.concat([pd.read_csv(p) for b in BANKS for p in
                  (HERE/b/'human_cpu').glob(f'*_supported_{m}_*.csv')],ignore_index=True)
        t=pd.read_csv(HERE/'supported_trials.csv')
        new=obs.assign(method=m).merge(t[PAIR+['one_nn']],on=PAIR,validate='one_to_one')
        assert len(new)==len(obs)==70 and new.groupby(KEY[:2]).size().eq(14).all()
        fits.append(new)
    t=pd.concat(fits)
    t.to_csv(HERE/'supported_mlp.csv',index=False,float_format='%.7f')
    base=pd.read_csv(HERE/'evidence_blend_mlp.csv')
    positive=pd.read_csv(HERE/'angular_mlp.csv').query('method=="positive"')
    q=pd.concat([base,positive,t]).pivot(index=KEY,columns='method',values='cpu_mlp').reset_index()
    q['originals']=q[['maxherding','uherding','fine_pc','pc']].max(axis=1,skipna=False)
    q=add_radius(q,'cpu_mlp')
    report(q,'MLP',candidates,[],[1400])


def report(q,head,arms,additional,limits,stem='supported'):
    refs=['originals','now3','times','positive','live_product','maxherding','uherding','fine_pc','pc65',*additional]
    out=pd.DataFrame(stats(q,head,arms,refs,limits))
    suffix='_mlp' if head=='MLP' else ''
    out.to_csv(HERE/f'{stem}{suffix}_summary.csv',index=False,float_format='%.7f')
    if stem=='supported_extra':
        t=out[out.limit.eq(1400)&out.reference.isin(['originals','now3','times','with_npc'])]
        print(t.groupby([t.condition.str.replace(r'\d+$','',regex=True),'reference']).agg({'n':'sum','wins':'sum','mean_pp':'mean'}).round(3))
        return
    print(out.query('condition=="clean" and limit==1400 and reference in ["originals","now3","times","positive","live_product"]').pivot(
           index=['bank','method'],columns='reference',values=['wins','mean_pp']).round(3).to_string())


if __name__=='__main__':
    if sys.argv[1]=='score':score()
    elif sys.argv[1]=='extra':score(True)
    elif sys.argv[1]=='neural':neural()
    else:fit(sys.argv[1],*map(int,sys.argv[2:]))
