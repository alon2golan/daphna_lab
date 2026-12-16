"""Rank the two new disagreement weights on validation before evaluating on test."""
import sys
import numpy as np
import pandas as pd
from available import (ALL, BANKS, HERE, KEY, PAIR, PARENT, METHODS, RULES, FIXED,
                       score, inputs, stats, comparisons, validation, lock)


def measure(b,valid):
    x,test,truth,e,y,_,_,_,_,ann=inputs(b)
    a=np.load(HERE/f'available_{b}.npz')
    assert b=='imagenet50' or 'cifar100n' in y
    if valid:test,truth=validation(b,e)
    rows=[]
    for c,v in y.items():
        for m in METHODS:
            ids=a[c+'_'+m]
            rows.extend(score(b,c,m,FIXED[b],ids,a[c+'_fine_pc'],e,v,ann,x,test,truth))
    t=pd.DataFrame(rows)
    old=pd.read_csv(HERE/f'support_mass_{b}.csv')
    check=t.merge(old,on=PAIR,validate='one_to_one')
    assert len(check)==40*len(y)
    if not valid:np.testing.assert_allclose(check.one_nn_x,check.one_nn_y,atol=1.e-6)
    return t


def exactly(s,blob):
    out=HERE/('available_'+s)
    if out.exists():assert out.read_bytes()==blob
    else:out.write_bytes(blob)


def main(valid):
    lock()
    if not valid:assert (HERE/'available_choice.txt').read_text().strip() in RULES
    t=pd.concat([measure(b,valid) for b in (BANKS if valid else ALL)],ignore_index=True)
    assert len(t)==(2320 if valid else 3920)
    assert t.groupby(KEY[:2]).annotation_sha256.nunique().eq(1).all()
    q=t.pivot(index=KEY,columns='method',values='one_nn').reset_index()
    if valid:
        exactly('validation.csv',t.to_csv(index=False,float_format='%.7f').encode())
        v=q[q.budget.le(1400)&q.condition.str.startswith('sym')]
        gain=v[RULES].sub(v[PARENT],axis=0).groupby(v.bank).mean()
        assert len(v)==168
        best=min(RULES,key=lambda m:(-gain[m].min(),-gain[m].mean()))
        exactly('choice.txt',(best+'\n').encode())
        print('Validation',gain,best)
        return
    val=pd.read_csv(HERE/'available_validation.csv')
    assert len(val.merge(t,on=PAIR,validate='one_to_one'))==len(val)
    exactly('trials.csv',t.to_csv(index=False,float_format='%.7f').encode())
    base=comparisons()
    refs=['maxherding','uherding','published','npc','originals','with_npc','extended','budget_oracle']
    q=q.merge(base[KEY+['fine_pc',*refs]],on=KEY,validate='one_to_one',suffixes=('','_ref'))
    assert len(q)==980
    np.testing.assert_allclose(q.fine_pc,q.fine_pc_ref,atol=1.e-6)
    out=pd.DataFrame(stats(q,'1NN',[PARENT,*RULES],['fine_pc',PARENT,*refs],[1400,2000]))
    out.to_csv(HERE/'available_summary.csv',index=False,float_format='%.7f')
    d=out[out.bank.isin(BANKS)&out.limit.eq(1400)&out.reference.isin([PARENT,'originals','with_npc'])]
    print(d.groupby([d.condition.str.rstrip('0123456789'),'method','reference']).agg(
        wins=('wins','sum'),n=('n','sum'),gain=('mean_pp','mean'),worst=('mean_pp','min')).round(3).to_string())


if __name__=='__main__':
    assert sys.argv[1] in ('valid','test')
    main(sys.argv[1]=='valid')
