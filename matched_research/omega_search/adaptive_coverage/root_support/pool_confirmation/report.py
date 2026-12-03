"""Score fixed-human transfer and component effects with exact pool and draw pairing."""
from pathlib import Path

import pandas as pd


HERE=Path(__file__).resolve().parent
STUDY=HERE.parents[1]
NATIVE=STUDY/"native_pool_confirmation"
SQRT="sqrt_vote_discount_support"
RAW="vote_discount_support"
H="uncovered_support"
PC="probcover"
HERDS=["maxherding","uherding","bootstrap"]
REFS=[RAW,H,PC,*HERDS]
KEY=["pool_seed","condition","budget","annotation_sha256"]
CASES=["clean","cifar100n","sym50","asym50"]
BUDGETS=[400,800,1200,1600,2000]
POOLS=[20261207,20261208]


def score():
    cells,summaries,gate=[],[],[]
    for name,metric in (("accuracy.csv","mlp"),("one_nn.csv","one_nn")):
        new=pd.read_csv(HERE/name)
        herd=pd.read_csv(NATIVE/name if metric=="mlp" else STUDY/"uncertain_pool_confirmation/one_nn.csv")
        herd=herd[herd.method.isin([H,*HERDS])]
        pc=pd.read_csv(NATIVE/"probcover"/name)
        data=pd.concat([new,herd,pc],ignore_index=True)
        data=data[data.condition.isin(CASES)&data.budget.isin(BUDGETS)]
        wide=data.pivot(index=KEY,columns="method",values=metric)
        if set(wide)!={SQRT,*REFS} or wide.shape!=(40,7) or wide.isna().any().any():
            raise ValueError("Unmatched pool, annotations, budget or method")
        by={}
        for (pool,c),g in wide.groupby(level=["pool_seed","condition"]):
            if list(sorted(g.index.get_level_values("budget")))!=BUDGETS:
                raise ValueError("Missing budget")
            gains=g[REFS].rsub(g[SQRT],axis=0).round(7)
            human_joint=int(gains[[RAW,H,PC]].gt(0).all(axis=1).sum())
            herd_joint=int(gains[[RAW,*HERDS]].gt(0).all(axis=1).sum())
            for ref in REFS:
                v=gains[ref]
                wins=int(v.gt(0).sum())
                by[pool,c,ref]=bool(v.mean()>=.5-1e-10 and wins>=4)
                summaries.append(dict(metric=metric,condition=c,pool_seed=pool,reference=ref,mean_pp=v.mean(),wins=wins,
                                      ties=int(v.eq(0).sum()),budgets=len(g),joint_wins_raw_H_PC=human_joint,
                                      joint_wins_raw_Max_U_bootstrap=herd_joint,passes=by[pool,c,ref]))
                for k,value in v.items():
                    cells.append(dict(zip(KEY,k),metric=metric,method=SQRT,reference=ref,candidate_accuracy=g.loc[k,SQRT],
                                      reference_accuracy=g.loc[k,ref],delta_pp=value))
        for c in CASES:
            gate.append(dict(metric=metric,condition=c,root_vs_raw_both=all(by[p,c,RAW] for p in POOLS),
                             root_vs_raw_H_PC_both=all(by[p,c,m] for p in POOLS for m in [RAW,H,PC]),
                             root_vs_raw_all_herding_both=all(by[p,c,m] for p in POOLS for m in [RAW,*HERDS])))
    for s,rows in (("paired_cells",cells),("paired_summary",summaries),("decisions",gate)):
        pd.DataFrame(rows).to_csv(HERE/f"{s}.csv",index=False,float_format="%.6f")
    print(pd.DataFrame(gate).to_string(index=False))


if __name__=="__main__":
    score()
