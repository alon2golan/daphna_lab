"""Matched CPU MLP for the two fixed radii and exact all-label histories."""
import sys
import numpy as np
import pandas as pd
from direction_anchor import HERE,FIXED,RADII
from transfer_cpu_report import STEPS,PAIR
from noise_cpu import membership

PRIMARY=['directed_ridge','directed_scalar']
EXTRA=['directed_ridge','directed']
def cases(b):
    return ['clean']+([] if b=='imagenet50' else ['cifar100n'])

def source(b,section):
    moved=FIXED[b]!=RADII[b]
    assert section in ('anchor','fine') and (moved or section=='anchor')
    tag='direction_anchor' if section=='anchor' and moved else 'direction'
    r=(RADII if section=='anchor' else FIXED)[b]
    arms=PRIMARY if section=='anchor' else EXTRA
    df=pd.read_csv(HERE/f'{tag}_{b}.csv')
    selected=df[df.condition.isin(cases(b))&df.method.isin(arms)&df.budget.isin(STEPS)]
    assert len(selected)==len(arms)*len(STEPS)*len(cases(b)) and selected.radius.eq(r/1000).all()
    return selected,np.load(HERE/f'{tag}_{b}.npz'),arms

def run(b,section):
    import local_check
    local_check.torch.set_num_threads(1)
    source_df,paths,arms=source(b,section)
    lookup=source_df.set_index(['condition','method','budget'])
    prefix='direction_'+section+'_'
    def select(bank,c,name,n,eligible,y):
        m=name.removeprefix(prefix)
        assert bank==b and m in arms
        ids=paths[m][:n]
        assert len(np.unique(ids))==len(ids)==n
        assert lookup.loc[c,m,n].membership_key==membership(eligible[ids],y[ids])
        return ids
    local_check.run(b,cases(b),[prefix+m for m in arms],STEPS,external=select)

if __name__=='__main__':run(*sys.argv[1:])
