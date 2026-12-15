"""Matched second classifier. All 5 selectors keep every observed label."""
import sys
import numpy as np
import pandas as pd
from noise_transfer import FIXED, HERE, membership
from transfer_cpu import orders,ref_frame
from transfer_cpu_report import PAIR

METHODS=['fine_pc','maxherding','uherding','disagreement','smooth']
STEPS=[400,800,1400]
def cases(b):
    return ['sym20','sym50']+(['cifar100n'] if b!='imagenet50' else [])

def panels(b):
    r=FIXED[b]
    p=pd.read_csv(HERE/f'scale_scores_{b}.csv')
    plain=p[p.method.eq('plain') & p.radius.eq(r)].assign(method='fine_pc')
    refs=ref_frame(b)
    refs=refs[refs.method.isin(['maxherding','uherding'])].assign(bank=b)
    raw=pd.read_csv(HERE/'noise_comparison.csv')
    raw=raw[raw.bank.eq(b)&raw.method.isin(['disagreement','smooth'])]
    t=pd.concat([f[PAIR+['one_nn']] for f in [plain,refs,raw]],ignore_index=True)
    t=t[t.condition.isin(cases(b)) & t.budget.isin(STEPS)]
    assert t.groupby('condition').annotation_sha256.nunique().eq(1).all()
    assert not t.duplicated(['condition','method','budget']).any() and len(t)==len(cases(b))*15
    return t

def run(b):
    import local_check
    local_check.torch.set_num_threads(1)
    a=panels(b).set_index(['condition','method','budget'])
    smooth=np.load(HERE/f'noise_radius_{b}.npz')
    direct=np.load(HERE/f'noise_fixed_{b}.npz')
    plain=np.load(HERE/f'scale_{b}.npz')[f'plain_{FIXED[b]}']
    def select(bank,c,method,n,eligible,y):
        m=method.removeprefix('noisec_')
        if m=='fine_pc':path=plain
        elif m=='disagreement':path=direct[c+'_'+m]
        elif m=='smooth':path=smooth[c+'_'+m]
        else:path=orders(bank,c,m)
        ids=path[:n]
        assert len(np.unique(ids))==len(ids)==n
        assert a.loc[c,m,n].membership_key==membership(eligible[ids],y[ids]),(bank,c,m,n)
        return ids
    local_check.run(b,cases(b),['noisec_'+m for m in METHODS],STEPS,external=select)

def report():
    rows=[]
    for b in FIXED:
        control=panels(b)
        for c in cases(b):
            for m in METHODS:
                d=pd.read_csv(HERE/b/f'human_cpu/{c}_noisec_{m}.csv')
                assert d.bank.eq(b).all() and d.condition.eq(c).all() and d.method.eq('noisec_'+m).all()
                assert sorted(d.budget)==STEPS and d.cpu_mlp.between(0,100).all()
                joined=d.assign(method=m).merge(control,on=PAIR,validate='one_to_one')
                assert len(joined)==3
                rows.append(joined)
    t=pd.concat(rows,ignore_index=True)
    assert len(t)==210 and t.seed.eq(0).all()
    t.to_csv(HERE/'noise_mlp.csv',index=False,float_format='%.7f')
    for field in ['cpu_mlp','one_nn']:
        x=t.pivot(index=['bank','condition','budget'],columns='method',values=field)
        for m in METHODS[-2:]:
            d=x[m]-x[METHODS[:3]].max(axis=1,skipna=False)
            print(field,m,d.groupby('condition').agg([lambda a:a.gt(.00001).sum(),'mean']).round(3))

if __name__=='__main__':
    if sys.argv[1]=='report':report()
    else:
        for b in sys.argv[1:]:run(b)
