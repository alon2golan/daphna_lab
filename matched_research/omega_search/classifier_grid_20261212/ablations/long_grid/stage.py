"""Freeze the ten validation leaders and verify all archived acquisition prefixes."""
from pathlib import Path
import sys,json
import numpy as np
import pandas as pd
ROOT=Path(__file__).resolve().parent
sys.path.insert(0,str(ROOT.parents[1]))
from core import labeled,validated,membership,metadata
df=pd.read_csv(ROOT.parent/'summary.csv')
v=df.query('end==1400 and draw==0').groupby(['name','regime']).val.mean().unstack()
v['score']=(v.clean+v.symmetric)/2
leaders=v.nlargest(10,'score')
leaders.to_csv(ROOT/'locked.csv',float_format='%.8f')
print(leaders.index.tolist())
ui=ROOT.parents[4]/'vast_herding_dashboard_20261120'
orig=pd.read_csv(ui/'paper_classifiers.csv')
for b in ['byol','simclr','imagenet50']:
    _,_,_,eligible,obs,_,_=validated(b)
    out={}
    for case,y in obs.items():
        ids=labeled(b,'uherding',case,eligible,y)
        ref=orig.query("bank==@b and condition==@case and method=='uherding'").sort_values('budget')
        assert len(ids)==2000 and len(ref)==20
        for row in ref.itertuples():
            i=ids[:row.budget]
            assert membership(eligible[i],y[i])==row.membership_key
        out[case]=ids
    np.savez(ROOT/f'{b}_initial.npz',**out)
    print(b,len(out))
