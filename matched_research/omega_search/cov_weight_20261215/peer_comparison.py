"""Common scale across fixed and dynamic weights, including the expanded path reference."""
import numpy as np
import pandas as pd
from peer_diversity import BANKS, KEY, HERE, PAIR, RULES, PATH, stats, comparisons
from available import RULES as NOISY


def read(name):return pd.read_csv(HERE/f'{name}.csv')


def wide(data,metric='one_nn'):
    assert data.seed.eq(0).all() and data.groupby(KEY[:2]).annotation_sha256.nunique().eq(1).all()
    return data.pivot(index=KEY,columns='method',values=metric).reset_index()


def compare():
    arms=[*RULES,*PATH,'instantf','both_scale','disagreement',*NOISY,'path_self','path_open']
    frames=[read(s+'_trials') for s in ['peer_diversity','route_weight','view_volume','available','path_control']]
    data=pd.concat(frames)
    checks=data[data.method.isin(arms)].copy()
    assert checks.groupby([*KEY,'method']).membership_key.nunique().eq(1).all()
    assert checks.groupby([*KEY,'method']).one_nn.nunique().eq(1).all()
    checks=checks.drop_duplicates([*KEY,'method'])
    q=wide(checks)
    assert len(q)==980 and q[arms].notna().all().all()
    refs=['originals','with_npc','extended','fine_pc','uherding','published','maxherding','npc','budget_oracle']
    q=q.merge(comparisons()[KEY+refs],on=KEY,validate='one_to_one')
    q['wide_path']=q[['extended','path_self','path_open']].max(axis=1)
    scores=stats(q,'1NN',arms,[*refs,'instantf','both_scale','disagreement','wide_path'],[1400,2000])
    fits=pd.concat([read('peer_diversity_mlp'),read('view_volume_mlp'),read('vote_online_mlp')],ignore_index=True)
    fits=fits[fits.method.isin(['agree_pair','instantf','both_scale'])]
    check=fits.merge(checks,on=PAIR,validate='one_to_one')
    assert len(check)==len(fits)==210
    np.testing.assert_allclose(check.one_nn_x,check.one_nn_y,atol=1.e-6)
    mlp=wide(fits,'cpu_mlp')
    assert len(mlp)==70 and mlp.notna().all().all()
    scores+=stats(mlp,'MLP',['agree_pair'],['instantf','both_scale'],[1400])
    t=pd.DataFrame(scores)
    t.to_csv(HERE/'peer_comparison.csv',index=False,float_format='%.7f')
    d=t[t.bank.isin(BANKS)&t.limit.eq(1400)&t.method.isin(arms[:-2])]
    d=d[d.reference.isin(['instantf','originals','wide_path'])]
    s=d.groupby(['metric','reference','method',d.condition.str.rstrip('0123456789')]).agg(
        wins=('wins','sum'),n=('n','sum'),mean=('mean_pp','mean'))
    print(s.round(3).unstack().to_string())


if __name__=='__main__':compare()
