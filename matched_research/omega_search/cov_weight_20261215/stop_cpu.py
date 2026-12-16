"""Confirm the simpler alternative on ImageNet50, where the first-batch check activated."""
import sys
import pandas as pd
import numpy as np
from class_votes import HERE,sha
from transfer_cpu_report import PAIR

BANK='imagenet50'
BUDGETS=list(range(200,1401,100))
SHARDS=3
def select():
    ids=np.load(HERE/f'pending_stop_{BANK}.npz')['ids']
    locked=pd.read_csv(HERE/'pending_stop_lock.csv').set_index('bank')
    assert sha(ids)==locked.loc[BANK].order_digest
    previous=np.load(HERE/f'immediate_orders_{BANK}.npz')['now3_scalar']
    np.testing.assert_array_equal(previous[:100],ids[:100])
    return ids

def fit(shard):
    import local_check
    local_check.torch.set_num_threads(1)
    assert 0<=shard<SHARDS
    ids=select()
    local_check.run(BANK,['clean'],['cv_stopped_'+str(shard)],BUDGETS[shard::SHARDS],
                    external=lambda b,c,m,n,eligible,y:ids[:n])

def report():
    select()
    stop=pd.read_csv(HERE/'pending_stop.csv').query('bank=="imagenet50" and condition=="clean" and budget<=1400')
    base=pd.read_csv(HERE/'immediate_mlp.csv').query('bank=="imagenet50" and condition=="clean"')
    pieces=[base.query('budget==100 and method=="now3"').drop(columns='one_nn')]
    for j in range(SHARDS):
        part=pd.read_csv(HERE/BANK/'human_cpu'/f'clean_cv_stopped_{j}.csv')
        assert sorted(part.budget)==BUDGETS[j::SHARDS] and part.method.eq('cv_stopped_'+str(j)).all()
        pieces.append(part)
    done=pd.concat(pieces).assign(method='stop')
    matched=stop.assign(method='stop').merge(done,on=PAIR,validate='one_to_one')
    assert len(matched)==14 and matched.cpu_mlp.between(0,100).all()
    matched.to_csv(HERE/'pending_stop_net.csv',index=False,float_format='%.7f')
    q=pd.concat([base,matched]).pivot(index='budget',columns='method',values='cpu_mlp')
    diff=q.stop-q[['pc','fine_pc','maxherding','uherding']].max(axis=1)
    print('Stopped discount',diff.gt(0).sum(),round(diff.mean(),4))
if __name__=='__main__':
    if sys.argv[1]=='report':report()
    else:fit(int(sys.argv[1]))
