"""Separate single comparison methods from budget-wise maxima for the wider 1NN check."""
import numpy as np
import pandas as pd
from class_report import comparisons, stats, KEY
from view_volume import HERE, BANKS, ARMS
from fermat_report import FERMAT


def controls():
    t=pd.read_csv(HERE/'view_volume_trials.csv')
    q=comparisons()
    primary=q[q.bank.isin(BANKS)&q.budget.le(1400)].copy()
    d=primary.merge(t[t.method.isin(ARMS)].pivot(index=KEY,columns='method',values='one_nn').reset_index(),
                    on=KEY, validate='one_to_one')
    f=pd.read_csv(HERE/'fermat_grid.csv')
    d=d.merge(f[KEY+FERMAT],on=KEY,validate='one_to_one')
    d['fermat_best']=d[FERMAT].max(axis=1,skipna=False)
    d['wide_check']=d[['originals','npc','fermat_best','typiclust','pc_calibrated']].max(axis=1,skipna=False)
    names=['maxherding','uherding','published','fine_pc','originals','npc','with_npc',
           'typiclust','pc_calibrated',*FERMAT,'fermat_best','budget_oracle','extended']
    assert len(d)==406 and d[names+ARMS].notna().all().all()
    np.testing.assert_allclose(d.wide_check,d.extended,atol=1.e-6)
    result=pd.DataFrame(stats(d,'1NN',ARMS,names,[1400]))
    result.to_csv(HERE/'view_controls.csv',index=False,float_format='%.7f')
    clean=result.query("condition=='clean' and method=='both_scale'")
    print(clean.groupby('reference').agg({'wins':'sum','ties':'sum','n':'sum','mean_pp':'mean'}).round(3))
    print(clean[clean.reference.isin(['typiclust','pc_calibrated','fermat_best','extended'])].pivot(
              index='bank',columns='reference',values=['wins','mean_pp']).round(3).to_string())


if __name__=='__main__':
    controls()
