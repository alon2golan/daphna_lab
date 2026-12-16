"""Test the immutable acquisition files. Match MLP and nearest-neighbor histories."""
import sys
import pandas as pd
import numpy as np
from angular import BANKS, EXTRA, HERE, orders, parent, METHODS, inputs, pilot, cases, winner
from transfer_cpu_report import PAIR
from class_report import stats, comparisons
from noise_report import KEY
from vote_report import add_radius


def fit(b,shard,total,extra=False):
    import local_check
    local_check.torch.set_num_threads(1)
    m="positive" if extra else winner()
    a=orders(b)[m]
    assert 0<=shard<total
    def select(bank,condition,method,n,eligible,y):
        assert bank==b
        return a[:n]
    local_check.run(b,cases(b),[f'buckets_{m}_{shard}'],list(range(100,1401,100))[shard::total],external=select)


def report(extra=False):
    stem="angular_extra" if extra else "angular"
    expected=1600 if extra else 2320
    val=pd.concat([pd.read_csv(HERE/f'angular_validation_{b}.csv') for b in BANKS])
    assert len(val)==420
    rows=[]
    for b in (EXTRA if extra else BANKS):
        x,test,truth,eligible,y,_,_,_,_,ann=inputs(b)
        assert b=='imagenet50' or 'cifar100n' in y
        refs=parent(b)
        for m,a in orders(b).items():
            old=refs['instantf' if m=='twoview' else 'now3']
            sim=test@x[a].T
            for n in range(100,2001,100):
                ids=a[:n]
                owner=ids[sim[:,:n].argmax(1)]
                changed=len(np.setdiff1d(ids,old[:n]))
                for c,v in y.items():
                    rows.append(dict(bank=b,condition=c,budget=n,method=m,seed=0,vs_parent=changed,
                             annotation_sha256=ann[c][1],membership_key=pilot.membership(eligible[ids],v[ids]),
                             one_nn=100*np.mean(v[owner]==truth)))
    t=pd.DataFrame(rows)
    assert len(t)==expected and len(t.merge(val,on=PAIR,validate='one_to_one'))==(0 if extra else 280)
    parent_df=pd.read_csv(HERE/('vote_other.csv' if extra else 'vote_online.csv'))
    assert len(t.merge(parent_df,on=KEY+['seed','annotation_sha256'],validate='many_to_one'))==len(t)
    t.to_csv(HERE/f'{stem}_trials.csv',index=False,float_format='%.7f')
    q=pd.concat([t,parent_df]).pivot(index=KEY,columns='method',values='one_nn').reset_index()
    cols=['now3','maxherding','uherding','published','fine_pc','npc','originals','extended','with_npc','budget_oracle']
    q=q.merge(comparisons()[KEY+cols],on=KEY,validate='one_to_one')
    assert len(q)==expected//4 and not q[METHODS].isna().any().any()
    out=pd.DataFrame(stats(q,'1NN',METHODS,cols+['instantf'],[1400,2000]))
    out.to_csv(HERE/f'{stem}_summary.csv',index=False,float_format='%.7f')
    print(out.query('limit==1400 and condition=="clean" and reference in ["now3","instantf","originals","extended"]').pivot(
        index=['method','bank'],columns='reference',values=['wins','mean_pp']).round(2).to_string())


def neural():
    t=pd.read_csv(HERE/'angular_trials.csv')
    fitted=[]
    for m in [winner(),'positive']:
        obs=pd.concat([pd.read_csv(p) for b in BANKS for p in
                       (HERE/b/'human_cpu').glob(f'*_buckets_{m}_*.csv')],ignore_index=True)
        obs['method']=m
        fit=t[PAIR+['one_nn']].merge(obs[PAIR+['cpu_mlp']],on=PAIR,validate='one_to_one')
        assert len(fit)==len(obs)==70 and fit.groupby(KEY[:2]).size().eq(14).all()
        fitted.append(fit)
    fit=pd.concat(fitted,ignore_index=True)
    fit.to_csv(HERE/'angular_mlp.csv',index=False,float_format='%.7f')
    base=pd.read_csv(HERE/'evidence_blend_mlp.csv')
    old=pd.read_csv(HERE/'vote_online_mlp.csv')
    q=pd.concat([fit,old,base]).pivot(index=KEY,columns='method',values='cpu_mlp').reset_index()
    q['originals']=q[['maxherding','uherding','fine_pc','pc']].max(axis=1,skipna=False)
    q=add_radius(q,'cpu_mlp')
    out=pd.DataFrame(stats(q,'MLP',[winner(),'positive'],['now3','instantf','maxherding','uherding','fine_pc','pc65','originals'],[1400]))
    out.to_csv(HERE/'angular_mlp_summary.csv',index=False,float_format='%.7f')
    print(out.query('reference in ["originals","now3","instantf"]')[['bank','condition','method','reference','wins','mean_pp']].round(3))


if __name__=='__main__':
    if sys.argv[1]=='report':report()
    elif sys.argv[1]=='extra':report(True)
    elif sys.argv[1]=='neural':neural()
    elif sys.argv[1]=="positive":fit(sys.argv[2],*map(int,sys.argv[3:]),extra=True)
    else:fit(sys.argv[1],*map(int,sys.argv[2:]))
