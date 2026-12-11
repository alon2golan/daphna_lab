"""Compare the immutable new order against all registered same-bank controls."""
from pathlib import Path

import pandas as pd

ROOT=Path(__file__).resolve().parent
ARM="nearest_rival_coverage"
CORE=("maxherding","uherding","probcover","pc_calibrated")
CASES=("clean","sym20","sym30","sym40","sym50")
KEY=["bank","condition","budget","seed","annotation_sha256"]


def promotes(bank):
    table=pd.read_csv(ROOT/bank/"one_nn_summary.csv")
    cuts=table[table.reference.eq("strongest_four")].set_index("condition")
    if not set(CASES).issubset(cuts.index): raise ValueError("Incomplete primary screen")
    return bool(cuts.loc["clean","passes"] or cuts.loc[list(CASES[1:]),"passes"].sum()>=3)


def score(bank,metric):
    folder=ROOT/bank
    nearest=metric=="one_nn"
    data=pd.read_csv(folder/("nearest.csv" if nearest else "accuracy.csv"))
    budgets=tuple(range(100,1401,100)) if nearest else (100,400,800,1400)
    cases=(*CASES,"cifar100n") if bank!="imagenet50" else CASES
    if not nearest and not promotes(bank):
        cases=[c for c in cases if c in ("clean","cifar100n")]
    candidate=data[data.method.eq(ARM)]
    expected=pd.MultiIndex.from_product([cases,budgets],names=["condition","budget"])
    actual=candidate.set_index(expected.names).index
    if not actual.is_unique or len(actual.symmetric_difference(expected)) or not candidate.seed.eq(0).all():
        raise ValueError("Incorrect preregistered grid")
    controls=pd.read_csv(ROOT/"reference_checks.csv")
    controls=controls[controls.bank.eq(bank)].copy()
    if nearest:
        cal=data[data.method.eq("pc_calibrated")]
        prior=cal.merge(controls[controls.method.eq("pc_calibrated")],on=[*KEY,"method"],validate="one_to_one",suffixes=("_cpu","_native"))
        if len(prior)!=len(cases)*4 or (prior.one_nn_cpu-prior.one_nn_native).abs().gt(.02000001).any():
            raise ValueError("Calibrated ProbCover replay does not match archived native 1NN")
        controls=pd.concat([controls[~controls.method.eq("pc_calibrated")],cal],ignore_index=True)
    joined=candidate[KEY+[metric]].merge(controls[KEY+["method",metric]],on=KEY,validate="one_to_many",suffixes=("_candidate","_reference"))
    core=joined[joined.method.isin(CORE)]
    if len(core)!=len(candidate)*4: raise ValueError("Missing mandatory matched reference")
    winners=core.sort_values([metric+"_reference","method"],ascending=[False,True]).drop_duplicates(KEY)
    winners=winners.assign(reference="strongest_four")
    joined=joined.assign(reference=joined.method)
    combined=pd.concat([joined,winners],ignore_index=True)
    combined["delta_pp"]=(combined[metric+"_candidate"]-combined[metric+"_reference"]).round(6)
    combined.to_csv(folder/(metric+"_paired.csv"),index=False,float_format="%.6f")
    records=[]
    for (c,r),g in combined.groupby(["condition","reference"]):
        delta=g.delta_pp
        wins=int(delta.gt(0).sum())
        records.append(dict(bank=bank,condition=c,reference=r,metric=metric,budgets=len(g),wins=wins,ties=int(delta.eq(0).sum()),
                            mean_pp=delta.mean(),passes=len(g)==len(budgets) and delta.mean()>=.5-1e-10 and wins>=(12 if nearest else 3)))
    pd.DataFrame(records).to_csv(folder/(metric+"_summary.csv"),index=False,float_format="%.6f")
    if nearest:
        decision=pd.DataFrame([dict(bank=bank,expand_synthetic_mlp=promotes(bank))])
        decision.to_csv(folder/"decision.csv",index=False)
