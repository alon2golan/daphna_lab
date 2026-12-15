"""Run the exact same CPU evaluation on the reciprocal-list ablation."""
import sys
import numpy as np
import pandas as pd
from transfer_table import BANKS,HERE
from transfer_cpu_report import STEPS, PAIR

METHOD='mutual_source'

def fit(b):
    import local_check
    local_check.torch.set_num_threads(1)
    order=np.load(HERE/f'links_{b}.npz')[METHOD]
    def select(bank,case,method,n,eligible,y):
        assert bank==b and method==METHOD
        return order[:n]
    cases=['clean']+([] if b=='imagenet50' else ['cifar100n'])
    local_check.run(b,cases,[METHOD],STEPS,external=select)

def report():
    rows=[]
    for b in BANKS:
        scores=pd.read_csv(HERE/f'links_{b}.csv')
        for c in (['clean'] if b=='imagenet50' else ['clean','cifar100n']):
            fits=pd.read_csv(HERE/b/f'human_cpu/{c}_{METHOD}.csv')
            assert fits.method.eq(METHOD).all() and fits.bank.eq(b).all() and fits.condition.eq(c).all()
            assert sorted(fits.budget)==STEPS
            pair=fits.merge(scores[PAIR+['one_nn']],on=PAIR,validate='one_to_one')
            assert len(pair)==14 and pair.cpu_mlp.between(0,100).all()
            rows.append(pair)
    data=pd.concat(rows,ignore_index=True)
    assert len(data)==126
    all_scores=pd.concat([pd.read_csv(HERE/'transfer_mlp.csv'),data])
    assert all_scores.groupby(['bank','condition']).annotation_sha256.nunique().eq(1).all()
    t=all_scores.pivot(index=['bank','condition','budget'],columns='method',values='cpu_mlp')
    assert not t.isna().any().any()
    d=(t[METHOD]-t[['plain','uherding','maxherding']].max(axis=1)).round(6)
    print(pd.concat([d.gt(0).groupby(level=[0,1]).sum(),d.groupby(level=[0,1]).mean().round(3)],axis=1))
    data.to_csv(HERE/'mutual_mlp.csv',index=False,float_format='%.7f')

if __name__=='__main__':
    if sys.argv[1]=='report':report()
    else:fit(sys.argv[1])
