"""Match scalar results only after checking the history, budget and complete annotation pins."""
from pathlib import Path
import sys
import numpy as np
import pandas as pd
from weights import ARMS,check

HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parent))
from paired_acquisition_scores import compare,KEY,write,summarize

FULL=KEY+['test_count','method','membership_key']
PARENT='uherding_replay'
SCREEN=(100,400,800,1400)


def report():
    check()
    files=list(HERE.glob('*/nearest/*.csv'))
    if not files:
        print('Awaiting complete selection histories')
        return
    scores=pd.concat([pd.read_csv(f) for f in files],ignore_index=True)
    assert set(scores.method)<={PARENT,*ARMS}
    assert scores.test_count.eq(np.where(scores.bank.eq('imagenet50'),2500,10000)).all()
    assert scores.groupby(['bank','condition','method']).budget.apply(lambda x:sorted(x)==list(range(100,1401,100))).all()
    assert scores.groupby(['bank','condition']).annotation_sha256.nunique().eq(1).all()
    assert scores.seed.eq(0).all()
    assert scores.shared_replayed_parent.between(100,scores.budget).all()
    assert scores.loc[scores.method==PARENT,'shared_replayed_parent'].equals(scores.loc[scores.method==PARENT,'budget'])
    assert scores.query("budget==100").groupby(['bank','condition']).membership_key.nunique().eq(1).all()
    files=list(HERE.glob('*/native/*.csv'))
    if files:
        native=pd.concat([pd.read_csv(f) for f in files],ignore_index=True)
        scores=scores.merge(native[FULL+['mlp','provenance']],on=FULL,how='left',validate='one_to_one')
        assert len(native)==scores.mlp.count()
    else:
        scores['mlp']=np.nan
    refs=pd.read_csv(HERE.parent/'graph_variance_weight_20261211/accuracy.csv')
    parent=refs[refs.method.eq('uherding')]
    cold=scores.query("budget==100").merge(parent,on=KEY+['membership_key'],validate='many_to_one')
    assert len(cold)==len(scores.query("budget==100"))
    np.testing.assert_allclose(cold.one_nn_x,cold.one_nn_y,rtol=0,atol=1e-5)
    mlp=cold.dropna(subset=['mlp_x'])
    np.testing.assert_allclose(mlp.mlp_x,mlp.mlp_y,rtol=0,atol=1e-5)
    tuned=pd.read_csv(HERE.parent/'radius_winners_20261212/accuracy.csv')
    tuned=tuned.loc[tuned.method=='unit_tuned'].assign(method='pc_tuned')
    scores=scores.sort_values(['bank','condition','method','budget'])
    write(scores,HERE/'accuracy.csv')
    with_tuned=pd.concat([scores,tuned[KEY+['method','mlp','one_nn']]],ignore_index=True)
    pairs=compare(with_tuned,refs,list(ARMS),
                  {a:[PARENT,'pc_tuned']+(['pair_margin'] if a=='chance_margin' else []) for a in ARMS})
    if pairs.empty:
        return
    groups=KEY+['metric','candidate']
    more=[]
    for ref,members in [('best_matched',['best_three','pc_calibrated',PARENT]),
                        ('best_with_tuned',['best_three','pc_calibrated',PARENT,'pc_tuned'])]:
        p=pairs[pairs.reference.isin(members)]
        p=p[p.groupby(groups).reference.transform('nunique').eq(len(members))]
        if not p.empty:
            more.append(p.loc[p.groupby(groups).reference_accuracy.idxmax()].assign(reference=ref))
    pairs=pd.concat([pairs,*more],ignore_index=True)
    write(pairs,HERE/'paired.csv')
    write(summarize(pairs),HERE/'summary.csv')
    screen=pairs.query("metric=='mlp' and budget in @SCREEN")
    table=screen.groupby(['candidate','bank','condition','reference']).delta_pp.agg(
        cells='size',wins=lambda s:(s>0).sum(),mean_pp='mean').reset_index()
    write(table,HERE/'screen.csv')
    print(scores.groupby('bank')[['one_nn','mlp']].count())
    print(table.query("reference=='best_matched' and cells==4 and wins>=3 and mean_pp>=.5").round(3).to_string(index=False))


if __name__=='__main__':
    report()
