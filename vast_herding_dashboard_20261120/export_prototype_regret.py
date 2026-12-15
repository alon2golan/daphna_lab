"""Build the focused page from the audited scores and the two fixed-radius pilots."""
from pathlib import Path
import pandas as pd
import numpy as np

HERE = Path(__file__).resolve().parent
STUDY = HERE.parent / "matched_research/omega_search/transfer_weight_20261213"
KEY = ["bank", "condition", "budget", "seed", "annotation_sha256"]
BASE = ["maxherding", "probcover", "uherding", "released_uherding"]
AUX = ["npc_original", "weighted_npc_original", "typiclust"]
FAMILY = ("regret_", "cross_", "brier_", "distinct_", "conditional_", "total_", "own_", "direct_", "blend_")


def export():
    main = pd.read_csv(HERE / "acquisition_review.csv")
    main = main[main.method.isin(BASE + AUX) | main.method.str.startswith(FAMILY)]
    controls = pd.read_csv(STUDY / "other_controls.csv")
    controls["parent"] = controls.method
    pilot = pd.read_csv(STUDY / "encoder_pairs.csv")
    assert set(pilot.method) == {"cross_pc", "cross_max"}
    assert set(controls.method) == set(BASE[:3])
    extra = pd.concat([controls, pilot], ignore_index=True)
    assert set(extra.bank) == {"barlow", "moco"} and extra.seed.eq(0).all()
    assert len(extra) == 2 * 2 * 5 * 14
    cols = KEY + ["method", "parent", "mlp", "one_nn"]
    df = pd.concat([main[cols + ["changed"]], extra[cols]], ignore_index=True)
    assert df.groupby(KEY[:4]).annotation_sha256.nunique().eq(1).all()
    assert df[df.condition.eq("cifar100n")].annotation_sha256.eq(
        "fbe91e5598e2311cdd78a17f0123c76b4000446c044027f5584f096597fe5319").all()
    assert not df.duplicated(KEY + ["method"]).any()
    assert df.mlp.between(0, 100).all()
    assert df.loc[~df.method.isin(AUX), "one_nn"].between(0, 100).all()
    for metric in ("mlp", "one_nn"):
        scores = df.pivot(index=KEY, columns="method", values=metric)
        for method, group in df[df.method.str.startswith(FAMILY)].groupby("method"):
            ref = group.parent.unique().item()
            assert ref == {"pc":"probcover", "max":"maxherding", "release":"released_uherding"}[method.rsplit("_", 1)[1]]
            a = group.set_index(KEY)[metric]
            gain = a - scores.loc[a.index, ref]
            assert gain.notna().all() and gain[a.index.get_level_values("budget") == 100].abs().max() < 1e-6
        if metric == "mlp":
            best = scores[BASE].max(axis=1)
            for data, field in [(main, "best_four_pp"), (pilot, "parent_pp")]:
                trial = data[data.method.str.startswith(FAMILY)].set_index(KEY)
                ref = best.reindex(trial.index) if field == "best_four_pp" else trial.parent_accuracy
                np.testing.assert_allclose(trial.mlp - ref, trial[field], atol=1.e-6, rtol=0)
    path = HERE / "prototype_regret.csv"
    df.sort_values(KEY + ["method"]).to_csv(path, index=False, float_format="%.6f")
    print(len(df), "verified observations in", path.name)


if __name__ == "__main__":
    export()
