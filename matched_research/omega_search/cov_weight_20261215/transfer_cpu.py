"""The original 300 epoch CPU MLP on each frozen order and reference."""
from pathlib import Path
import sys
import numpy as np
import pandas as pd
from pilot import BASE,HERE,ABL,membership,validated
from transfer_votes import ROOT,PINS,references
from spread_cpu import STEPS,cases

def orders(b,case,method):
    if b in PINS:
        if method in ('cold_source','probcover','nearest_spread'):
            return np.load(HERE/f'transfer_{b}.npz')[method]
        folder='geometry' if method=='maxherding' else case
        return np.load(ROOT/b/f'orders/{folder}/{method}.npz')['local']
    if method=='maxherding':return np.load(ABL/f'long_grid/orders/{b}/maxherding.npz')['ids']
    if method=='uherding':return np.load(ABL/f'long_grid/{b}_initial.npz')[case]
    raise ValueError(method)

def ref_frame(b):
    if b in PINS:
        ref=references(b)
        c=pd.read_csv(HERE/f'transfer_{b}.csv')
        return pd.concat([ref,c[c.method.isin(['cold_source','nearest_spread'])]])
    return pd.read_csv(BASE/f'adaptive_coverage/split_20261208/exports/{b}/accuracy.csv')

def fit(b,methods):
    import local_check
    local_check.torch.set_num_threads(2 if b in PINS else 1)
    t=ref_frame(b).set_index(['condition','method','budget'])
    def select(bank,c,name,budget,eligible,y):
        m=name.removeprefix('tc_')
        ids=orders(b,c,m)[:budget]
        assert len(np.unique(ids))==len(ids)==budget
        assert ids.min()>=0 and ids.max()<len(y)
        r=t.loc[(c,m,budget)]
        assert r.membership_key==membership(eligible[ids],y[ids]),(bank,c,m,budget)
        return ids
    local_check.run(b,cases(b),[('tc_'+m if b in PINS else m) for m in methods],STEPS,external=select)

if __name__=='__main__':
    fit(sys.argv[1],sys.argv[2:])
