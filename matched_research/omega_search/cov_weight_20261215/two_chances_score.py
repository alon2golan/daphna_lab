"""Evaluate sealed acquisitions, keeping validation, held-out outcomes and additional encoders separate."""
import sys
import numpy as np
import pandas as pd
from two_chances import ALL,BANKS,HERE,inputs,pilot,sha,lock,NEW,REFS,TRIAL,sequences,original
from grid_validation import validation
from peer_diversity import PAIR,KEY,comparisons,stats


def prototype_score(x,queries,y,ids,classes):
    sums=np.zeros((classes,x.shape[1]),dtype=x.dtype)
    np.add.at(sums,y[ids],x[ids])
    present=np.flatnonzero(np.bincount(y[ids],minlength=classes))
    direction=pilot.unit(sums[present])
    return present[(queries@direction.T).argmax(axis=1)]


def scores(b):
    x,test,truth,e,y,_,_,_,_,ann=inputs(b)
    val,yval=validation(b,e)
    assert b=='imagenet50' or 'cifar100n' in y
    saved=sequences(b)
    pin=pd.read_csv(HERE/'two_chances_lock.csv').set_index(['bank','condition','method'])
    result=[]
    for c,v in y.items():
        for m in TRIAL:
            a=saved[c+'_'+m] if m in NEW else original(b,c,m)
            assert sha(a)==pin.loc[(b,c,m),'order_digest']
            ref=original(b,c,'mix_available' if m.startswith('mix_') else 'available')
            sim=test@x[a].T
            valid=val@x[a[:1400]].T
            for n in range(100,2001,100):
                ids=a[:n]
                row=dict(bank=b,condition=c,method=m,budget=n,seed=0,annotation_sha256=ann[c][1],
                         membership_key=pilot.membership(e[ids],v[ids]),
                         changed=len(np.setdiff1d(ids,ref[:n])),
                         one_nn=100*np.mean(v[ids[sim[:,:n].argmax(1)]]==truth))
                if n<=1400:
                    row['valid_nn']=100*np.mean(v[ids[valid[:,:n].argmax(1)]]==yval)
                    if n in [400,800,1400]:
                        pred=prototype_score(x,val,v,ids,50 if b=='imagenet50' else 100)
                        row['valid_prototype']=100*np.mean(pred==yval)
                result.append(row)
        print(b,c,'scored',flush=True)
    out=pd.DataFrame(result)
    old=pd.concat([pd.read_csv(HERE/f'available_{s}trials.csv') for s in ('','mix_')])
    replay=out.merge(old,on=PAIR,validate='one_to_one')
    assert len(replay)==len(out)//2
    np.testing.assert_allclose(replay.one_nn_x,replay.one_nn_y,atol=1.e-6)
    path=HERE/f'two_chances_scores_{b}.csv'
    data=out.to_csv(index=False,float_format='%.7f').encode()
    if path.exists():assert path.read_bytes()==data
    else:path.write_bytes(data)


def report():
    lock()
    t=pd.concat([pd.read_csv(HERE/f'two_chances_scores_{b}.csv') for b in ALL])
    assert len(t)==7840 and t.groupby(KEY[:2]).annotation_sha256.nunique().eq(1).all()
    assert t.changed.between(0,t.budget-100).all() and not t.duplicated(KEY+['method']).any()
    assert t.valid_nn.notna().equals(t.budget.le(1400))
    assert t.valid_prototype.notna().equals(t.budget.isin([400,800,1400]))
    val=t[t.budget.le(1400)].drop(columns='one_nn')
    t=t.drop(columns=['valid_nn','valid_prototype'])
    t.to_csv(HERE/'two_chances_trials.csv',index=False,float_format='%.7f')
    val.to_csv(HERE/'two_chances_validation.csv',index=False,float_format='%.7f')
    q=t.pivot(index=KEY,columns='method',values='one_nn').reset_index()
    refs=['originals','maxherding','fine_pc','published','uherding','npc','with_npc','extended','budget_oracle']
    q=q.merge(comparisons()[KEY+refs],on=KEY,validate='one_to_one')
    assert len(q)==980
    summary=pd.DataFrame(stats(q,'1NN',NEW,[*refs,*REFS],[1400,2000]))
    summary.to_csv(HERE/'two_chances_summary.csv',index=False,float_format='%.7f')
    f=summary[summary.reference.eq('originals')&summary.bank.isin(BANKS)&summary.limit.eq(1400)]
    print(f.groupby([f.condition.str.rstrip('02345'),'method']).agg(w=('wins','sum'),n=('n','sum'),
          mean=('mean_pp','mean'),low=('mean_pp','min')).round(3).to_string())


if __name__=='__main__':
    if sys.argv[1]=='report':report()
    else:scores(sys.argv[1])
