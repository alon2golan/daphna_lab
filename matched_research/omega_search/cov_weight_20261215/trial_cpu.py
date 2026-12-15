"""Run the unmodified 300-epoch CPU MLP on matched histories from a new selector."""
import sys
import numpy as np
import pandas as pd
from noise_cpu import HERE,FIXED,STEPS,PAIR,cases,membership

TRIALS={'represented':['missing_class','two_limit'],
        'support_mass':['mass_disagreement','coverage_first','priority']}

def source(tag):
    df=pd.read_csv(HERE/f'{tag}_raw.csv')
    df=df[df.method.isin(TRIALS[tag]) & df.budget.isin(STEPS) & df.condition.isin(['sym20','sym50','cifar100n'])]
    assert len(df)==42*len(TRIALS[tag]) and not df.duplicated(['bank','method','condition','budget']).any()
    return df

def run(tag,b):
    import local_check
    local_check.torch.set_num_threads(1)
    data=source(tag)
    data=data[data.bank.eq(b)].set_index(['condition','method','budget'])
    paths=np.load(HERE/f'{tag}_{b}.npz')
    def select(bank,c,name,n,eligible,y):
        m=name.removeprefix(tag+'_')
        assert bank==b and m in TRIALS[tag]
        ids=paths[c+'_'+m][:n]
        assert len(np.unique(ids))==len(ids)==n
        assert data.loc[c,m,n].membership_key==membership(eligible[ids],y[ids])
        return ids
    local_check.run(b,cases(b),[tag+'_'+m for m in TRIALS[tag]],STEPS,external=select)

def report(tag):
    data=source(tag)
    pieces=[]
    for b in FIXED:
        for c in cases(b):
            for m in TRIALS[tag]:
                key=tag+'_'+m
                f=pd.read_csv(HERE/b/f'human_cpu/{c}_{key}.csv')
                assert f.bank.eq(b).all() and f.condition.eq(c).all() and f.method.eq(key).all()
                assert sorted(f.budget)==STEPS and f.cpu_mlp.between(0,100).all()
                pieces.append(f.assign(method=m))
    all_rows=pd.concat(pieces).merge(data[PAIR+['one_nn']],on=PAIR,validate='one_to_one')
    assert len(all_rows)==42*len(TRIALS[tag]) and all_rows.seed.eq(0).all()
    control=pd.read_csv(HERE/'noise_mlp.csv')
    test=pd.concat([control,all_rows],ignore_index=True)
    assert test.groupby(['bank','condition']).annotation_sha256.nunique().eq(1).all()
    assert test.groupby(['bank','condition','budget']).size().eq(len(TRIALS[tag])+5).all()
    all_rows.to_csv(HERE/f'{tag}_mlp.csv',index=False,float_format='%.7f')
    for k in ('one_nn','cpu_mlp'):
        wide=test.pivot(index=['bank','condition','budget'],columns='method',values=k)
        d=wide[['disagreement',*TRIALS[tag]]].sub(wide[['fine_pc','maxherding','uherding']].max(axis=1,skipna=False),axis=0).round(6)
        print(k,'wins and mean over best of three')
        group=d.index.get_level_values('condition').str.replace(r'\d+$','',regex=True)
        print(pd.concat([d.gt(0).groupby(group).sum(),d.groupby(group).mean().round(2)],axis=0).to_string())
if __name__=='__main__':
    tag=sys.argv[1]
    if sys.argv[2]=='report':report(tag)
    else:
        for b in sys.argv[2:]:run(tag,b)
