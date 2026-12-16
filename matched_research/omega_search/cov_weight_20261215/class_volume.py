"""Size-adapted class counts on the same frozen eligible pool."""
import sys
import pandas as pd
import numpy as np
from class_votes import VOLUME,HERE,FIXED,generate,valid,lock

def validate():
    t=pd.DataFrame([r for b in FIXED for r in valid(b,'volume')])
    assert len(t)==504
    prev=pd.read_csv(HERE/'cv_validation.csv')
    a=t[t.method.isin(['scalar','unit'])]
    overlap=a.merge(prev,on=['bank','condition','method','budget'],validate='one_to_one')
    assert len(overlap)==len(a)==252
    for k in ['one_nn','prototype']:
        np.testing.assert_allclose(overlap[k+'_x'],overlap[k+'_y'],atol=1e-6)
    t.to_csv(HERE/'cv_volume_validation.csv',index=False,float_format='%.7f')
    for metric in ['one_nn','prototype']:
        all_rows=pd.concat([prev,t[t.method.isin(VOLUME)]])
        view=all_rows.query('condition=="clean"').pivot(index=['bank','budget'],columns='method',values=metric)
        print(metric,view.sub(view.scalar,axis=0).groupby(level=0)[['blend','cap','leading']].mean().round(3).to_string())
if __name__=='__main__':
    for b in sys.argv[1:]:
        if b=='lock':lock('volume')
        elif b=='valid':validate()
        else:generate(b,'volume',VOLUME)
