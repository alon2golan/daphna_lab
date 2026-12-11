"""Independently recompute reported comparisons from the exported, hash-matched accuracies."""
from pathlib import Path

import numpy as np
import pandas as pd


ROOT = Path(__file__).resolve().parent
CORE = ["maxherding", "uherding", "probcover"]
PAPER = CORE + ["released_uherding", "pc_calibrated", "typiclust"]
PANELS = {"core_max_u_pc": CORE, "strongest_paper": PAPER, "expanded_with_direct": PAPER + ["spectral_direct"]}
IDENTITY = ["bank", "condition", "budget", "seed", "annotation_sha256"]


def audit(root=ROOT):
    scores = pd.read_csv(root / "accuracy.csv")
    pairs = pd.read_csv(root / "paired.csv")
    summary = pd.read_csv(root / "summary.csv")
    assert not scores.duplicated(IDENTITY + ["method"]).any()
    core = scores[scores.method.isin(CORE)].copy()
    assert core[["mlp", "one_nn"]].notna().all().all()
    assert core.groupby(IDENTITY).method.nunique().eq(3).all()
    assert not core[IDENTITY].drop_duplicates().duplicated(IDENTITY[:-1]).any()
    if pairs.empty:
        assert summary.empty
        print(f"{len(core)} original reference rows verified. Candidate pairs pending.")
        return
    assert not pairs.duplicated(IDENTITY+["candidate","reference","metric","sample"]).any()
    assert pairs.seed.eq(0).all() and pairs["sample"].eq("official_test").all()
    assert pairs.annotation_sha256.str.fullmatch("[0-9a-f]{64}").all()
    for metric, d in pairs.groupby("metric"):
        assert metric in ("mlp","one_nn")
        values = scores.pivot(index=IDENTITY, columns="method", values=metric)
        for (candidate, reference), rows in d.groupby(["candidate", "reference"]):
            options = PANELS.get(reference, [reference])
            cells = rows.set_index(IDENTITY)
            raw = values.loc[cells.index]
            assert raw[[candidate,*options]].notna().all().all()
            best = raw[options].max(axis=1)
            np.testing.assert_allclose(raw[candidate], cells.candidate_accuracy, atol=2e-5, rtol=0)
            np.testing.assert_allclose(best, cells.reference_accuracy, atol=2e-5, rtol=0)
            np.testing.assert_allclose(raw[candidate]-best, cells.delta_pp, atol=2e-5, rtol=0)
            # Equal scores permit any tied winner, independent of display ordering.
            for winner, group in cells.groupby("winning_reference"):
                assert winner in options
                np.testing.assert_allclose(raw.loc[group.index,winner], best.loc[group.index], atol=2e-5, rtol=0)
    keys = ["bank","metric","condition","candidate","reference","comparison","seed","sample"]
    assert not summary.duplicated(keys+["scope"]).any()
    groups = pairs.groupby(keys)
    for row in summary.itertuples(index=False):
        q = groups.get_group(tuple(getattr(row,key) for key in keys))
        if row.scope=="native_four":
            assert row.metric=="mlp"
            q = q[q.budget.isin([100,400,800,1400])]
        else:
            assert row.scope=="100_1400"
        assert len(q)==row.budgets and q.delta_pp.gt(0).sum()==row.wins and q.delta_pp.eq(0).sum()==row.ties
        np.testing.assert_allclose(q.delta_pp.mean(),row.mean_pp,rtol=0,atol=2e-5)
    print(f"{len(pairs)} paired comparisons and {len(summary)} summaries verified from source accuracies.")


if __name__ == "__main__":
    audit()
