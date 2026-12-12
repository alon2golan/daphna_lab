"""Paired test-image uncertainty on full 1NN curves, conditional on the frozen training run."""
from pathlib import Path
import sys

import numpy as np
import pandas as pd

ROOT=Path(__file__).resolve().parent
sys.path.insert(0,str(ROOT.parent/"prototype_jackknife_20261212"))
from orders import DATA,FULL,CASES,checked_inputs
sys.path.insert(0,str(FULL.parent))
from portable_intervals import anchors, normalize, stratified, BUDGETS


def run():
    _, conditions=checked_inputs()
    original=pd.read_csv(FULL/"nearest.csv")
    core=["maxherding","uherding","probcover"]
    original=original[original.method.isin(core)]
    quick=pd.read_csv(ROOT/"nearest_replay.csv")
    bank=normalize(np.load(DATA/"eligible.npy"))
    test=normalize(np.load(DATA/"test.npy"))
    truth=np.load(DATA/"test_targets.npy")
    geometry={}
    effects={}
    for case in CASES:
        draw,_,observed=conditions[case]
        correct={}
        for method in [*core,"learned_blend","half_blend"]:
            if method in core:
                name=f"uherding_{case}_{draw}" if method=="uherding" else method
                seq=np.load(DATA/"orders"/f"{name}.npy")
                expected=original[(original.condition==case)&(original.method==method)]
            else:
                with np.load(ROOT/"orders"/f"{case}_{method}.npz") as f:
                    seq=f["local"]
                expected=quick[(quick.condition==case)&(quick.method==method)]
            key=seq.tobytes()
            if key not in geometry:
                geometry[key]=anchors(bank,test,seq,False)
            correct[method]=(observed[geometry[key]]==truth).astype(np.int8)
            np.testing.assert_allclose(100*correct[method].mean(1),expected.sort_values("budget").accuracy,atol=1e-6,rtol=0)
        refs=np.stack([correct[name] for name in core])
        best=refs[refs.sum(axis=2).argmax(0),np.arange(len(BUDGETS))]
        for reference,base in (("best_three",best),("half_blend",correct["half_blend"])):
            effects[case,reference]=100*(correct["learned_blend"]-base).mean(0)
    columns=[]
    rows=[]
    scopes={case:[case] for case in CASES}
    scopes["symmetric20_50"]=[f"sym{r}" for r in (20,30,40,50)]
    scopes["asymmetric20_50"]=[f"asym{r}" for r in (20,30,40,50)]
    for scope,group in scopes.items():
        for reference in ("best_three","half_blend"):
            d=np.mean([effects[c,reference] for c in group],axis=0)
            rows.append(dict(scope=scope,reference=reference,metric="one_nn",mean_pp=d.mean(),test_count=len(d),
                methods_conditioned_and_draw_fixed=True,bootstrap_replicates=3000))
            columns.append(d)
    intervals=stratified(np.stack(columns,axis=1),truth,n=3000,seed=20261212)
    table=pd.DataFrame(rows).assign(lo95_pp=intervals[0],hi95_pp=intervals[1])
    table.to_csv(ROOT/"nearest_intervals.csv",index=False,float_format="%.6f")
    print(table[table.scope.isin(["sym40","sym50","symmetric20_50"])].to_string(index=False))


if __name__=="__main__":
    run()
