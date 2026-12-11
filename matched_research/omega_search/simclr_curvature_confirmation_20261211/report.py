"""Reconstruct both head comparisons from the independent SimCLR accuracy export."""
import json
from pathlib import Path

import numpy as np
import pandas as pd


ROOT = Path(__file__).resolve().parent
LINEAR = "radius_outer_bootstrap"
SHAPES = (LINEAR, LINEAR+"_exp", LINEAR+"_log")
REFS = ("maxherding", "uherding", "probcover", "pc_calibrated")


def report():
    manifest = json.loads((ROOT/"annotations.json").read_text())
    score = pd.read_csv(ROOT/"accuracy.csv")
    paired = pd.read_csv(ROOT/"paired.csv").set_index(["condition","budget","candidate"]).sort_index()
    assert len(score) == 168 and len(paired) == 96
    assert set(score.method) == set(REFS+SHAPES) and set(score.budget) == {100,400,800,1400}
    assert score.pool_seed.eq(manifest["pool_seed"]).all() and score.seed.eq(manifest["classifier_seed"]).all()
    assert score.membership_key.str.fullmatch("[a-f0-9]{64}").all()
    assert score.annotation_sha256.eq(score.condition.map(manifest["annotation_sha256"])).all()
    assert not paired.index.has_duplicates
    for metric in ("mlp","one_nn"):
        table = score.pivot(index=["condition","budget"],columns="method",values=metric)
        assert table.shape == (24,7) and table.notna().all().all()
        members = table[list(SHAPES)].assign(both=table[list(SHAPES[1:])].min(axis=1))
        for label, ref in {"best_reference_gain":table[list(REFS)].max(axis=1),
                           **{"minus_"+m:table[m] for m in REFS+(LINEAR,)}}.items():
            delta = members.sub(ref,axis=0).stack().sort_index()
            assert delta.index.equals(paired.index)
            np.testing.assert_allclose(delta.to_numpy(),paired[metric+"_"+label].to_numpy(),atol=1e-6)
    totals = paired.groupby(["condition","candidate"]).agg(
        budgets=("mlp_best_reference_gain","size"),
        wins=("mlp_best_reference_gain",lambda v:int(v.gt(0).sum())),
        mean_vs_best_pp=("mlp_best_reference_gain","mean"),
        mean_vs_linear_pp=("mlp_minus_"+LINEAR,"mean"))
    totals["passes_vs_references"] = totals.wins.ge(3) & totals.mean_vs_best_pp.round(6).ge(.5)
    totals["passes_curvature_test"] = totals.passes_vs_references & totals.mean_vs_linear_pp.round(6).gt(0)
    totals.to_csv(ROOT/"gate.csv",float_format="%.4f")
    return totals


if __name__ == "__main__":
    print(report().to_string())
