"""Validate all trajectories before constructing paired contrasts."""
import json
from pathlib import Path
import sys
import numpy as np
import pandas as pd
from regret import ARMS,check
HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parent))
from paired_acquisition_scores import KEY, compare, summarize,write

CHECKS=(100,400,800,1400)
FULL=KEY+['method','test_count','membership_key']


def aggregate():
    assert check()
    paths=sorted(HERE.glob('*/nearest/*.csv'))
    if not paths:
        print('Waiting for the first complete 1,400-label history')
        return
    frame=pd.concat([pd.read_csv(f) for f in paths],ignore_index=True)
    controls=pd.read_csv(HERE.parent/'graph_variance_weight_20261211/accuracy.csv')
    assert frame.seed.eq(0).all() and not frame.duplicated(KEY+['method']).any()
    assert frame.test_count.eq(np.where(frame.bank=='imagenet50',2500,10000)).all()
    assert frame.method.isin(ARMS).all() and frame.one_nn.between(0,100).all()
    receipt=[]
    for (bank,case,arm),group in frame.groupby(['bank','condition','method']):
        assert sorted(group.budget)==list(range(100,1401,100))
        folder=HERE/bank/'rounds'/case/arm
        seen=set()
        for r in group.sort_values('budget').iloc[1:].itertuples():
            j=json.loads((folder/f'{r.budget-100:04d}.json').read_text())
            assert (j['bank'],j['condition'],j['method'],j['budget'])==(bank,case,arm,r.budget)
            assert j['membership_key']==r.membership_key and j['annotation_sha256']==r.annotation_sha256
            ids=set(j['selected_global'])
            assert len(ids)==100 and not seen.intersection(ids)
            seen.update(ids)
            receipt.append({k:v for k,v in j.items() if k!='selected_global'})
    write(pd.DataFrame(receipt),HERE/'checks.csv')
    fits=sorted(HERE.glob('*/native/*.csv'))
    if fits:
        scores=pd.concat([pd.read_csv(f) for f in fits],ignore_index=True)
        assert scores.mlp.between(0,100).all()
        frame=frame.merge(scores[FULL+['mlp']],on=FULL,how='left',validate='one_to_one')
        assert frame.mlp.count()==len(scores)
    else:
        frame['mlp']=np.nan
    first=frame.loc[frame.budget.eq(100)].copy()
    first['method']=np.where(first.method.str.endswith('_pc'),'probcover','uherding')
    linked=first.merge(controls,on=KEY+['method','membership_key'],validate='many_to_one')
    assert len(linked)==len(first)
    for k in ('mlp','one_nn'):
        valid=linked[k+'_x'].notna()
        np.testing.assert_allclose(linked.loc[valid,k+'_x'],linked.loc[valid,k+'_y'],atol=1.e-5,rtol=0)
    write(frame,HERE/'accuracy.csv')
    tuned=pd.read_csv(HERE.parent/'radius_winners_20261212/plain_mlp.csv').assign(method='pc_tuned')
    panel=pd.concat([frame,tuned[KEY+['method','mlp','one_nn']]],ignore_index=True)
    pairs=compare(panel,controls,ARMS,{arm:['pc_tuned']+([arm.replace('regret','total')] if 'regret' in arm else []) for arm in ARMS})
    more=[]
    group=KEY+['metric','candidate']
    for name,targets in [('best_four',['best_three','pc_calibrated']),('best_nine',['best_eight','pc_tuned'])]:
        p=pairs[pairs.reference.isin(targets)]
        p=p[p.groupby(group).reference.transform('nunique').eq(len(targets))]
        if len(p):more.append(p.loc[p.groupby(group).reference_accuracy.idxmax()].assign(reference=name))
    pairs=pd.concat([pairs,*more],ignore_index=True)
    assert not pairs.duplicated(group+['reference']).any()
    write(pairs,HERE/'paired.csv')
    write(summarize(pairs),HERE/'summary.csv')
    primary=pairs[(pairs.metric=='mlp') & pairs.budget.isin(CHECKS)]
    screening=primary.groupby(['bank','condition','candidate','reference']).delta_pp.agg(cells='size',wins=lambda x:(x>0).sum(),ties=lambda x:(x==0).sum(),mean_pp='mean').reset_index()
    write(screening,HERE/'screen.csv')
    decisions=[]
    for (bank,c,arm),g in screening[screening.candidate.str.startswith('regret')].groupby(['bank','condition','candidate']):
        rows=g.set_index('reference')
        strong=rows.loc['best_three']
        ref=arm.replace('regret','total')
        ready=strong.cells==4 and ref in rows.index and rows.loc[ref,'cells']==4
        passed=ready and strong.wins>=3 and strong.mean_pp>=.5 and rows.loc[ref,'mean_pp']>0
        decisions.append(dict(bank=bank,condition=c,candidate=arm,wins=int(strong.wins),cells=int(strong.cells),
            gap_to_three=strong.mean_pp,gap_to_total=rows.loc[ref,'mean_pp'] if ref in rows.index else np.nan,
            gate=('pass' if passed else 'fail') if ready else 'pending'))
    if decisions:
        gate=pd.DataFrame(decisions)
        write(gate,HERE/'gate.csv')
        print(gate.round(3).to_string(index=False))
    print(len(frame),'paired 1NN points and',frame.mlp.count(),'MLP points')


if __name__=='__main__':
    aggregate()
