"""Keep historical checks separate from fresh, matched classifier comparisons."""
from pathlib import Path
import sys
import numpy as np
import pandas as pd

ROOT=Path(__file__).resolve().parent
sys.path.insert(0,str(ROOT.parent))
from paired_acquisition_scores import write,KEY

MAPPING={"probcover":"graph_variance_weight","regret_pc":"prototype_regret",
         "joint_pc":"coverage_margin","cross_pc":"co_coverage","released_chance":"coverage_margin",
         "paired_margin":"coverage_margin","chance_margin":"chance_margin","uherding_replay":"chance_margin"}


def main():
    files=sorted(ROOT.glob("*/*/matched/*.csv"))+sorted(ROOT.glob("imagenet50/clean/primary.csv"))
    if not files:return
    tables={name:pd.read_csv(ROOT.parent/f"{name}_20261212"/"accuracy.csv")
            for name in set(MAPPING.values())-{"graph_variance_weight"}}
    tables["graph_variance_weight"]=pd.read_csv(ROOT.parent/"graph_variance_weight_20261211/accuracy.csv")
    scores=[]
    for f in files:
        d=pd.read_csv(f)
        assert d.acquisition_seed.eq(0).all() and d.eval_seed.isin([0,1,2]).all()
        assert d.mlp.between(0,100).all() and d.test_count.eq(np.where(d.bank=="imagenet50",2500,10000)).all()
        for m,g in d.groupby("method"):
            parent=tables[MAPPING[m]]
            keys=["bank","method","condition","budget","membership_key","annotation_sha256"]
            ref=g.merge(parent[keys+["mlp"]],on=keys,validate="many_to_one")
            assert len(ref)==len(g)
            np.testing.assert_allclose(ref.archive_seed_zero,ref.mlp_y,atol=1e-5,rtol=0)
        scores.append(d.assign(path=f.stem))
    data=pd.concat(scores,ignore_index=True)
    k=["bank","condition","method","eval_seed","budget"]
    assert data.groupby(k).prediction_sha256.nunique().eq(1).all()
    data=data.drop_duplicates(k)
    write(data,ROOT/"accuracy.csv")
    pairs=[]
    join=["bank","condition","eval_seed","budget","annotation_sha256"]
    for method,ref in [("regret_pc","probcover"),("joint_pc","probcover"),("cross_pc","probcover"),
                       ("released_chance","paired_margin"),("chance_margin","uherding_replay")]:
        first=data.query("method==@method")
        second=data.query("method==@ref")
        g=first.merge(second,on=join,validate="one_to_one",suffixes=("_new","_old"))
        if g.empty:continue
        initial=g[g.budget.eq(100)]
        assert (initial.prediction_sha256_new==initial.prediction_sha256_old).all()
        assert (g[g.budget.gt(100)].membership_key_new!=g[g.budget.gt(100)].membership_key_old).all()
        p=g[join].copy()
        p["candidate"],p["reference"]=method,ref
        p["candidate_accuracy"],p["reference_accuracy"]=g.mlp_new,g.mlp_old
        p["delta_pp"]=(p.candidate_accuracy-p.reference_accuracy).round(6)
        pairs.append(p)
    if not pairs:return
    matches=pd.concat(pairs,ignore_index=True)
    write(matches,ROOT/"paired.csv")
    sums=matches.groupby(["bank","condition","candidate","reference","eval_seed"]).delta_pp.agg(
        measured="size",wins=lambda x:(x>0).sum(),ties=lambda x:(x==0).sum(),mean_pp="mean").reset_index()
    sums["complete"]=sums.measured==4
    write(sums,ROOT/"summary.csv")
    print(sums.round(3).to_string(index=False))


if __name__=="__main__":main()
