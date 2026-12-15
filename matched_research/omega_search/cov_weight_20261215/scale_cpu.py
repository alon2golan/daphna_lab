"""Check the two newly stronger fixed ProbCover radii using the matched MLP loop."""
import sys
import numpy as np
import pandas as pd
from transfer_cpu_report import HERE,PAIR,STEPS
EXTRA_RADII={'moco':625,'imagenet50':825}

def fit(b):
    import local_check
    local_check.torch.set_num_threads(2)
    r=EXTRA_RADII[b]
    order=np.load(HERE/f'scale_{b}.npz')[f'plain_{r}']
    def select(bank,case,method,n,eligible,y):
        assert bank==b and method==f'pc{r}'
        return order[:n]
    cases=['clean']+([] if b=='imagenet50' else ['cifar100n'])
    local_check.run(b,cases,[f'pc{r}'],STEPS,external=select)

def report():
    out=[]
    for b,r in EXTRA_RADII.items():
        scores=pd.read_csv(HERE/f'scale_scores_{b}.csv')
        scores=scores[scores.method.eq('plain') & scores.radius.eq(r)]
        for c in (['clean'] if b=='imagenet50' else ['clean','cifar100n']):
            fit=pd.read_csv(HERE/b/f'human_cpu/{c}_pc{r}.csv')
            assert fit.method.eq(f'pc{r}').all() and fit.bank.eq(b).all() and fit.condition.eq(c).all()
            assert sorted(fit.budget)==STEPS
            pair=fit.assign(method='plain').merge(scores[PAIR+['one_nn']],on=PAIR,validate='one_to_one')
            assert len(pair)==14 and pair.cpu_mlp.between(0,100).all()
            out.append(pair.assign(method='fine_pc',radius=r/1000))
    new=pd.concat(out,ignore_index=True)
    assert len(new)==42
    df=pd.concat([pd.read_csv(HERE/f'{tag}_mlp.csv') for tag in ['transfer','mutual']]+[new])
    assert df.groupby(['bank','condition']).annotation_sha256.nunique().eq(1).all()
    q=df.pivot(index=['bank','condition','budget'],columns='method',values='cpu_mlp')
    assert len(q)==126 and q.fine_pc.notna().sum()==42
    best=q[['plain','maxherding','uherding','fine_pc']].max(axis=1)
    for m in ['mutual_source','cold_source']:
        x=(q[m]-best).round(6)
        print(m,pd.concat([x.gt(0).groupby(level=[0,1]).sum(),x.groupby(level=[0,1]).mean().round(3)],axis=1))
    new.to_csv(HERE/'fine_mlp.csv',index=False,float_format='%.7f')

if __name__=='__main__':
    if sys.argv[1]=='report':report()
    else:fit(sys.argv[1])
