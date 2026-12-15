"""Use the same lab training loop for the radius-matched spread and parent arms."""
import sys
import pandas as pd
import numpy as np
from spread import HERE, RADII
STEPS=list(range(100,1401,100))
def cases(bank):return ['clean']+(['cifar100n'] if bank!='imagenet50' else [])
def fit(bank):
    import local_check
    local_check.torch.set_num_threads(2)
    orders=np.load(HERE/f'spread_{bank}.npz')
    def select(bk,c,m,b,eligible,y):
        assert bk==bank
        return orders[m.removeprefix('sp_')][:b]
    local_check.run(bank,cases(bank),['sp_plain','sp_spread'],STEPS,external=select)
def report():
    out=[]
    for bank in RADII:
        t=pd.read_csv(HERE/f'spread_{bank}.csv')
        for c in cases(bank):
            for m in ['plain','spread']:
                rec=pd.read_csv(HERE/bank/f'human_cpu/{c}_sp_{m}.csv')
                assert rec.method.eq('sp_'+m).all() and sorted(rec.budget)==STEPS
                rec['method']=m
                joined=t.merge(rec,validate='one_to_one')
                assert len(joined)==len(STEPS)
                out.append(joined)
    d=pd.concat(out)
    scores=d.pivot(index=['bank','condition','budget'],columns='method',values='cpu_mlp')
    print(scores.assign(diff=scores.spread-scores.plain))
    d.to_csv(HERE/'spread_cpu.csv',index=False,float_format='%.7f')
if __name__=='__main__':
    if sys.argv[1]=='report':report()
    else:fit(*sys.argv[1:])
