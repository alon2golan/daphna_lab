"""Archive eligible indices and CPU score records without exporting annotation arrays."""
import sys
import numpy as np
import pandas as pd
from radius_repeats import BANKS, HERE, LEAD, frozen


def pack():
    cpu=frozen('cpu_pairs').query('method==@LEAD')
    heads=[]
    for b in BANKS:
        selected={}
        for p in sorted((HERE/b/'orders').glob('*/'+LEAD+'.npz')):
            selected['original_'+p.parent.name]=np.load(p)['local']
        for p in sorted((HERE/'locked'/b).glob('*.npz')):
            selected[p.stem]=np.load(p)['selected']
        assert len(selected)==(49 if b=='imagenet50' else 51)
        if b!='imagenet50':np.testing.assert_array_equal(selected['original_cifar100n'],selected['fixed_cifar100n'])
        np.savez_compressed(HERE/f'conflict_controls_{b}.npz',**selected)
        for c in cpu[cpu.bank.eq(b)].condition.unique():
            heads.append(frozen(b+'/cpu/'+c+'_unit'))
    pd.concat(heads).to_csv(HERE/'conflict_control_cpu.csv',index=False)


def order(b,c,draw='original'):
    with np.load(HERE/f'conflict_controls_{b}.npz') as z:
        return z[f'{draw}_{c}']


if __name__=='__main__':pack()
