"""Pair the strongest reference at each budget with Graph prediction. Track the fixed parent separately."""
import numpy as np
import pandas as pd
from view_split import HERE, ARMS
from class_report import comparisons, stats, KEY
from mass_balance import BANKS
from fermat_report import FERMAT
from vote_report import add_radius


def report():
    q=comparisons()
    raw=pd.read_csv(HERE/'view_split_trials.csv')
    methods=raw[raw.method.isin(ARMS)].pivot(index=KEY,columns='method',values='one_nn')
    q=q[q.bank.isin(BANKS)&q.budget.le(1400)].merge(methods.reset_index(),on=KEY,validate='one_to_one')
    q=q.merge(pd.read_csv(HERE/'fermat_grid.csv')[KEY+FERMAT],on=KEY,validate='one_to_one')
    q['fermat_best']=q[FERMAT].max(axis=1,skipna=False)
    refs=['maxherding','uherding','published','fine_pc','originals','npc','with_npc','typiclust',
          'pc_calibrated',*FERMAT,'fermat_best','budget_oracle','extended']
    assert len(q)==406 and q[refs+ARMS].notna().all().all()
    np.testing.assert_allclose(q[['originals','npc','fermat_best','typiclust','pc_calibrated']].max(axis=1),q.extended)
    one=pd.DataFrame(stats(q,'1NN',ARMS,refs,[1400]))
    one.to_csv(HERE/'view_split_controls.csv',index=False,float_format='%.7f')
    fits=pd.read_csv(HERE/'view_split_mlp.csv')
    fixed=pd.read_csv(HERE/'consensus_readouts.csv')
    full=pd.concat([fits,fixed])
    assert full.groupby(KEY).annotation_sha256.nunique().eq(1).all() and full.seed.eq(0).all()
    h=full.pivot(index=KEY,columns='method',values='cpu_mlp').reset_index()
    base=['maxherding','uherding','fine_pc','published','pc']
    assert len(h)==70 and h[[*base,'instantf','visual_prediction']].notna().all().all()
    h['originals']=h[base].max(axis=1)
    h=add_radius(h,'cpu_mlp')
    mlp=pd.DataFrame(stats(h,'MLP',['visual_prediction'],['originals','instantf'],[1400]))
    mlp.to_csv(HERE/'view_split_mlp_delta.csv',index=False,float_format='%.7f')
    print(mlp.round(3).to_string(index=False))
    both=[]
    for metric,frame in [('1NN',q),('MLP',h)]:
        selected=frame[KEY+['visual_prediction','instantf','originals','maxherding','uherding','published','fine_pc']].copy()
        selected['vs_best']=selected.visual_prediction-selected.originals
        selected['vs_mix']=selected.visual_prediction-selected.instantf
        both.append(selected.assign(metric=metric))
    out=pd.concat(both,ignore_index=True)
    out.to_csv(HERE/'view_split_paired.csv',index=False,float_format='%.7f')
    print(out.query("condition=='clean' and metric=='1NN' and vs_best<=0").round(3).to_string(index=False))
    print(one.query("method=='visual_prediction' and condition=='clean'").groupby('reference').agg(
        wins=('wins','sum'),n=('n','sum'),gain=('mean_pp','mean')).round(3))


if __name__=='__main__':report()
