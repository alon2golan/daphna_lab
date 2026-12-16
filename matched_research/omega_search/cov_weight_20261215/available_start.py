"""Change only the initial 100 images in both closer-disagreement selectors."""
import hashlib
import sys
import numpy as np
import pandas as pd

from available import (ALL, BANKS, HERE, KEY, PAIR, PARENT, FIXED, inputs, geometry, picker,
                       pilot, sha, stats, comparisons, validation)
from available_score import exactly
from noise_transfer import score

BASE=[PARENT,'available']
ARMS=['mix_disagreement','mix_available']


def start_picker(start,method):
    later=picker(method)
    def choose(g,edges,threshold,ids,w,current):
        if not len(ids):return start.copy()
        return later(g,edges,threshold,ids,w,current)
    return choose


def build(b):
    x,_,_,_,y,ball,_,near,_,_=inputs(b)
    assert b in ALL and (b=='imagenet50' or 'cifar100n' in y)
    g,edges,base=geometry(b,x,ball)
    earlier=np.load(HERE/f'available_{b}.npz')
    start=np.load(HERE/f'peer_diversity_{b}.npz')['instantf'][:100]
    seq={}
    for c,v in y.items():
        for control,m in zip(BASE,ARMS):
            if c=='clean':
                old=pilot.order('pc_closer_every_vote',x,x,near,g,v,base,edges,
                                choose=start_picker(base[:100],control))
                np.testing.assert_array_equal(old,earlier[c+'_'+control])
            seq[c+'_'+m]=pilot.order('pc_closer_every_vote',x,x,near,g,v,start,edges,
                                     choose=start_picker(start,control))
        print(b,c,'checked',flush=True)
    p=HERE/f'available_mix_{b}.npz'
    if p.exists():
        saved=np.load(p)
        for k,v in seq.items():np.testing.assert_array_equal(v,saved[k])
    else:np.savez_compressed(p,**seq)


def lock():
    rows=[]
    for b in ALL:
        a=np.load(HERE/f'available_mix_{b}.npz')
        ref=np.load(HERE/f'available_{b}.npz')
        start=np.load(HERE/f'peer_diversity_{b}.npz')['instantf'][:100]
        for name in a.files:
            c,_,m=name.partition('_')
            ids=a[name]
            orig=ref[c+'_'+BASE[ARMS.index(m)]]
            np.testing.assert_array_equal(ids[:100],start)
            assert len(ids)==len(np.unique(ids))==2000
            rows.append(dict(bank=b,condition=c,method=m,order_digest=sha(ids),
                changed=len(np.setdiff1d(ids[:1400],orig[:1400]))))
    assert len(rows)==98
    blob=pd.DataFrame(rows).to_csv(index=False).encode()
    exactly('mix_lock.csv',blob)
    print(hashlib.sha256(blob).hexdigest())


def scores():
    lock()
    rows=[]
    for b in ALL:
        x,test,truth,e,y,_,_,_,_,ann=inputs(b)
        assert b=='imagenet50' or 'cifar100n' in y
        a=np.load(HERE/f'available_mix_{b}.npz')
        ref=np.load(HERE/f'available_{b}.npz')
        for c,v in y.items():
            for control,m in zip(BASE,ARMS):
                ids=a[c+'_'+m]
                original=ref[c+'_'+control]
                for r in score(b,c,m,FIXED[b],ids,ids[:100],e,v,ann,x,test,truth):
                    n=r['budget']
                    r['changed']=len(np.setdiff1d(ids[:n],original[:n]))
                    rows.append(r)
    t=pd.DataFrame(rows)
    start=pd.read_csv(HERE/'peer_diversity_trials.csv').query("budget==100 and method=='instantf'")
    check=t[t.budget.eq(100)].assign(method='instantf').merge(start,on=PAIR,validate='many_to_one')
    assert len(t)==1960 and len(check)==98
    np.testing.assert_allclose(check.one_nn_x,check.one_nn_y,atol=1.e-6)
    exactly('mix_trials.csv',t.to_csv(index=False,float_format='%.7f').encode())
    full=pd.concat([t,pd.read_csv(HERE/'available_trials.csv')])
    assert full.groupby(KEY[:2]).annotation_sha256.nunique().eq(1).all()
    q=full.pivot(index=KEY,columns='method',values='one_nn').reset_index()
    refs=['originals','with_npc','extended','npc','maxherding','uherding','published','budget_oracle']
    q=q.merge(comparisons()[KEY+refs],on=KEY,validate='one_to_one')
    assert len(q)==980
    out=pd.DataFrame(stats(q,'1NN',ARMS,[*BASE,*ARMS,'fine_pc',*refs],[1400,2000]))
    out.to_csv(HERE/'available_mix_summary.csv',index=False,float_format='%.7f')
    g=out[out.bank.isin(BANKS)&out.limit.eq(1400)&out.reference.isin(['originals','with_npc',*BASE])]
    print(g.groupby([g.condition.str.rstrip('0123456789'),'method','reference']).agg(
        wins=('wins','sum'),n=('n','sum'),gain=('mean_pp','mean')).round(3).to_string())


if __name__=='__main__':
    if sys.argv[1]=='score':scores()
    elif sys.argv[1]=='lock':lock()
    else:build(sys.argv[1])
