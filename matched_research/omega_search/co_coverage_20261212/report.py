"""Validate all trajectories before constructing paired contrasts."""
import json
from pathlib import Path
import sys
import numpy as np
import pandas as pd
from product import ARMS,check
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
            assert 0 <= j['common_selections'] <= 100 and 0 <= j['mean_shared'] <= 1.000001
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
    def load(folder, arms):
        return pd.read_csv(HERE.parent/folder/"accuracy.csv").loc[lambda t: t.method.isin(arms),KEY+["method","mlp","one_nn"]]
    shared=load("shared_replacements_20261212/original",["shared_pc"])
    threshold=load("shared_threshold_20261212",["threshold_max"])
    margin=load("coverage_margin_20261212",["joint_pc","chance_pc","margin_pc"])
    chance=load("chance_margin_20261212",["chance_margin"])
    regret=load("prototype_regret_20261212",["regret_pc","regret_max"])
    tuned=pd.read_csv(HERE.parent/"radius_winners_20261212/plain_mlp.csv").assign(method="pc_tuned")
    panel=pd.concat([frame,shared,threshold,margin,chance,regret,tuned[KEY+["method","mlp","one_nn"]]],ignore_index=True)
    controls_by_arm={"joint_max":["threshold_max","chance_margin","rawjoint_max"],
                     "joint_pc":["shared_pc","chance_pc","rawjoint_pc"],
                     "cross_max":["threshold_max","regret_max","joint_max"],
                     "cross_pc":["shared_pc","regret_pc","joint_pc"],
                     "rawjoint_pc":["shared_pc","margin_pc","joint_pc"],
                     "rawjoint_max":["threshold_max","joint_max"]}
    pairs=compare(panel,controls,[*ARMS,"joint_pc"],{arm:[*ref,"pc_tuned"] for arm,ref in controls_by_arm.items()})
    assert not pairs.duplicated(KEY+["metric","candidate","reference"]).any()
    write(pairs,HERE/"paired.csv")
    write(summarize(pairs),HERE/"summary.csv")
    primary=pairs[pairs.metric.eq("mlp") & pairs.budget.isin(CHECKS)]
    stats=primary.groupby(["bank","condition","candidate","reference"]).delta_pp.agg(
        cells="size",wins=lambda x:(x>0).sum(),ties=lambda x:(x==0).sum(),mean_pp="mean").reset_index()
    write(stats,HERE/"screen.csv")
    eligible=stats[stats.reference.eq("best_three")].copy()
    eligible["screen_pass"]=(eligible.cells==4)&(eligible.wins>=3)&(eligible.mean_pp>=.5)
    write(eligible,HERE/"gate.csv")
    print(eligible.round(3).to_string(index=False))


if __name__ == "__main__":
    aggregate()
