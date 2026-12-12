"""Join classifiers by image-order and annotation provenance, then aggregate paired differences."""
import numpy as np
import pandas as pd

from measure import BUDGETS, DATA, FOUR, PORTABLE, ROOT, membership

KEY = ["condition", "draw", "seed", "budget", "annotation_sha256", "test_count"]
CORE = ["maxherding", "uherding", "probcover"]


def checked_native():
    all_scores = pd.read_csv(PORTABLE / "native.csv")
    scores = all_scores[all_scores.method.isin(CORE)].copy()
    eligible = np.load(DATA / "eligible_rows.npy")
    assert len(scores) == 10 * len(FOUR) * len(CORE)
    assert set(scores.budget) == set(FOUR) and scores.seed.eq(0).all() and scores.test_count.eq(10000).all()
    for (case, draw, method), group in scores.groupby(["condition", "draw", "method"]):
        file = f"uherding_{case}_{draw}.npy" if method == "uherding" else method + ".npy"
        order = np.load(DATA / "orders" / file)
        labels = np.load(DATA / f"observed_{case}_{draw}.npy")[eligible]
        for row in group.itertuples():
            ids = order[:row.budget]
            assert membership(eligible[ids], labels[ids]) == row.membership_key
    return scores


def pair():
    head = pd.read_csv(ROOT / "accuracy.csv").set_index(KEY)
    native = checked_native()
    same = native[native.method.eq("maxherding")].set_index(KEY).reindex(head.index)
    assert head.loc[same.membership_key.notna(), "membership_key"].equals(same.membership_key.dropna())
    frame = head.join(native.pivot(index=KEY, columns="method", values="accuracy"))
    nearest = pd.read_csv(PORTABLE / "nearest.csv")
    nearest = nearest[nearest.method.eq("maxherding")].set_index(KEY)
    frame["parent_1nn"] = nearest.accuracy.reindex(frame.index)
    assert not frame.parent_1nn.isna().any()
    refs = {name: [name] for name in [*CORE, "global", "simple", "parent_1nn"]}
    refs["best_core_native"] = CORE
    refs["best_same_labels"] = ["global", "simple", "parent_1nn"]
    refs["core_and_same_labels"] = [*CORE, *refs["best_same_labels"]]
    if (ROOT / "diffusion.csv").is_file():
        graph = pd.read_csv(ROOT / "diffusion.csv").set_index(KEY)
        matching = graph.index.intersection(frame.index)
        assert graph.loc[matching, "membership_key"].equals(frame.loc[matching, "membership_key"])
        frame["diffusion"] = graph.diffusion.reindex(frame.index)
        refs["diffusion"] = ["diffusion"]
        refs["external_with_diffusion"] = [*CORE, "simple", "parent_1nn", "diffusion"]
        refs["heads_with_diffusion"] = [*refs["best_same_labels"], "diffusion"]
        refs["all_with_diffusion"] = [*refs["core_and_same_labels"], "diffusion"]
    pairs = []
    for name, cols in refs.items():
        available = frame.loc[:, cols].dropna()
        if not available.empty:
            best = available.max(axis=1)
            candidate = frame.loc[available.index, "local"]
            pairs.append(pd.DataFrame(dict(candidate_accuracy=candidate, reference_accuracy=best,
                                           winning_reference=available.idxmax(axis=1), reference=name,
                                           delta_pp=(candidate - best).round(6))).reset_index())
    pairs = pd.concat(pairs, ignore_index=True)
    assert not pairs.duplicated(KEY + ["reference"]).any()
    def regime(key):
        return "symmetric" if key.startswith("sym") else "asymmetric" if key.startswith("asym") else key
    all_summaries = []
    for scope, budgets in (("four", FOUR), ("fourteen", BUDGETS)):
        group = pairs[pairs.budget.isin(budgets)]
        for cases in (group.condition, group.condition.map(regime)):
            table = group.assign(regime=cases).groupby(["regime", "reference"]).delta_pp.agg(
                comparisons="size", wins=lambda x: x.gt(0).sum(), ties=lambda x: x.eq(0).sum(), mean_pp="mean").reset_index()
            table["scope"] = scope
            table["expected"] = table.regime.map(lambda c: len(budgets) * (4 if c in ("symmetric", "asymmetric") else 1))
            table["complete"] = table.comparisons.eq(table.expected)
            all_summaries.append(table)
    for name, tab in [("paired", pairs), ("summary", pd.concat(all_summaries).drop_duplicates())]:
        destination = ROOT / (name + ".csv")
        pending = destination.with_suffix(".pending")
        tab.to_csv(pending, index=False, float_format="%.6f")
        pending.replace(destination)
    if "diffusion" in frame:
        other = [*CORE, "simple", "parent_1nn", "diffusion"]
        available = frame.loc[:, [*other, "local", "global"]].dropna()
        ranked = available[other]
        global_scores = pd.DataFrame(dict(
            candidate_accuracy=available["global"], best_external=ranked.max(axis=1),
            winning_external=ranked.idxmax(axis=1), gain_external=(available["global"]-ranked.max(axis=1)).round(6),
            gain_including_local=(available["global"]-available[[*other, "local"]].max(axis=1)).round(6)))
        global_scores.reset_index().to_csv(ROOT / "global_control.csv", index=False, float_format="%.6f")


if __name__ == "__main__":
    pair()
