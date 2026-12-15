"""Publish a CPU comparison only after all four matched scores are checked for every budget."""
import pandas as pd
from transfer_table import BANKS, EXTRA, HERE, BASE, KEYS

METHODS=['plain','maxherding','uherding','cold_source']
STEPS=list(range(100,1401,100))
PAIR=['bank','method',*KEYS]

def paired(bank,condition):
    extra=bank in EXTRA
    d=HERE/bank/'human_cpu'
    refs=pd.read_csv(BASE/f'adaptive_coverage/split_20261208/exports/{bank}/accuracy.csv').assign(bank=bank)
    refs=refs[refs.method.isin(['maxherding','uherding'])]
    names=['transfer'] if extra else ['coherence','spread']
    votes=pd.concat([pd.read_csv(HERE/f'{s}_{bank}.csv') for s in names])
    votes['method']=votes.method.replace({'probcover':'plain'})
    all_scores=pd.concat([refs,votes])
    expected=all_scores[all_scores.condition.eq(condition)&all_scores.budget.isin(STEPS)&all_scores.method.isin(METHODS)]
    assert len(expected)==56 and expected.seed.eq(0).all() and expected.annotation_sha256.nunique()==1
    records=[]
    for m in METHODS:
        key='tc_'+('probcover' if m=='plain' else m) if extra else ('sp_plain' if m=='plain' else m)
        v=pd.read_csv(d/f'{condition}_{key}.csv')
        assert v.method.eq(key).all() and sorted(v.budget)==STEPS,(bank,condition,key)
        records.append(v.assign(method=m))
    cpu=pd.concat(records)
    output=expected[PAIR+['one_nn']].merge(cpu,on=PAIR,validate='one_to_one')
    assert len(output)==56 and output.cpu_mlp.between(0,100).all()
    return output

def report():
    frames=[paired(b,c) for b in BANKS for c in (['clean'] if b=='imagenet50' else ['clean','cifar100n'])]
    result=pd.concat(frames)
    assert len(result)==504
    t=result.pivot(index=['bank','condition','budget'],columns='method',values='cpu_mlp')
    assert not t.isna().any().any()
    for ref in [t.plain,t.drop(columns='cold_source').max(axis=1)]:
        delta=t.cold_source.sub(ref).round(6)
        print(pd.concat([delta.groupby(level=[0,1]).mean(),delta.gt(0).groupby(level=[0,1]).sum()],axis=1))
    result.to_csv(HERE/'transfer_mlp.csv',index=False,float_format='%.7f')

if __name__=='__main__':report()
