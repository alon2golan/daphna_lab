"""How far can selecting among the 20 archived acquisition rules possibly go?"""
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parent
ARCHIVE = ROOT.parent / "adaptive_coverage/split_20261208/exports"
BANKS = ("byol", "simclr", "imagenet50")
CORE = ("maxherding", "uherding", "probcover")
FULL = (*CORE, "released_uherding", "pc_calibrated", "typiclust")
FAMILIES = ("gaussian", "radius", "hybrid", "literal")
FORMS = ("count", "inner_bootstrap", "outer_bootstrap", "inner_lc5", "outer_lc5")
HYBRID = {"count":"uncovered_support", "inner_bootstrap":"inner_bootstrap_support", "outer_bootstrap":"outer_bootstrap_support"}
METHODS = [HYBRID.get(f, f"hybrid_{f}") if family == "hybrid" else f"{family}_{f}" for family in FAMILIES for f in FORMS]
KEY = ["condition", "budget", "seed", "annotation_sha256"]


def scope(condition):
    if condition.startswith("sym"):
        return "symmetric"
    if condition.startswith("asym"):
        return "asymmetric"
    return condition


def compute():
    refs = pd.read_csv(ROOT / "archive_native.csv")
    results = []
    curves = []
    for bank in BANKS:
        raw = pd.read_csv(ARCHIVE / bank / "accuracy.csv")
        raw = raw[raw.budget.between(100, 1400)]
        ref = refs[(refs.bank == bank) & refs.budget.between(100, 1400)]
        w = raw.pivot(index=KEY, columns="method", values="mlp").loc[:, METHODS]
        panel = ref.pivot(index=KEY, columns="method", values="mlp").reindex(w.index)
        assert w.notna().all().all() and w.index.get_level_values("seed").unique().tolist() == [0]
        assert all(w.groupby(level="condition").size() == 14)
        assert panel[list(CORE)].notna().all().all()
        for m in CORE:
            parent = raw[raw.method.eq(m)].set_index(KEY).loc[w.index]
            other = ref[ref.method.eq(m)].set_index(KEY).loc[w.index]
            assert parent.membership_key.eq(other.membership_key).all()
            assert (panel[m] - parent.mlp).abs().max() < 1e-8
        for panel_name, required in (("three", CORE), ("six", FULL)):
            ceiling = panel.loc[:, required].max(axis=1, skipna=False)
            g = w.subtract(ceiling, axis=0).round(6)
            for regime in ("clean", "symmetric", "asymmetric", "cifar100n"):
                rows = g[[scope(s)==regime for s in g.index.get_level_values("condition")]]
                if rows.empty:
                    continue
                # A partial paper panel cannot support a whole-regime estimate.
                n = len(rows)
                complete = rows.notna().all(axis=1)
                if not complete.all():
                    results.append(dict(bank=bank, panel=panel_name, regime=regime,
                                        budgets=n, paired=int(complete.sum())))
                    continue
                for m in METHODS:
                    values = rows[m]
                    curves.append(dict(bank=bank,panel=panel_name,regime=regime,method=m,
                                       budgets=n,wins=int(values.gt(0).sum()),mean_pp=values.mean()))
                oracle = rows.max(axis=1)
                # Among the 20 fixed choices rank by observed mean gain, then name.
                scores = rows.mean().sort_index().sort_values(ascending=False,kind="stable")
                best = scores.index[0]
                wins = rows.gt(0).sum()
                results.append(dict(bank=bank,panel=panel_name,regime=regime,budgets=n,paired=n,
                                    hindsight_wins=int(oracle.gt(0).sum()),hindsight_mean=oracle.mean(),
                                    best_fixed=best,best_fixed_wins=int(wins[best]),best_fixed_mean=scores.iloc[0],
                                    largest_fixed_wins=int(wins.max())))
    totals = pd.DataFrame(results)
    per = pd.DataFrame(curves)
    pooled = []
    for (panel, regime), group in per.groupby(["panel", "regime"]):
        if set(group.bank) != set(BANKS):
            continue
        for test_bank in BANKS:
            train = group[group.bank.ne(test_bank)]
            means = train.pivot(index="method", columns="bank", values="mean_pp")
            # Choose the method maximizing its worst training-bank mean. Mean and name break ties.
            decision = pd.DataFrame({"floor":means.min(axis=1), "average":means.mean(axis=1)})
            m = decision.sort_index().sort_values(["floor","average"], ascending=False, kind="stable").index[0]
            out = group[(group.bank == test_bank) & (group.method == m)].iloc[0]
            pooled.append(dict(test_bank=test_bank, panel=panel, regime=regime, method=m,
                               training_bank_floor=decision.loc[m,"floor"], budgets=out.budgets,
                               wins=out.wins, mean_pp=out.mean_pp))
    for name, df in (("archive_ceiling", totals), ("archive_fixed_methods", per), ("archive_bank_transfer", pd.DataFrame(pooled))):
        df.to_csv(ROOT / f"{name}.csv", index=False, float_format="%.6f")
    return totals, pd.DataFrame(pooled)


if __name__ == "__main__":
    totals, pooled = compute()
    cols = ["bank","regime","paired","hindsight_wins","best_fixed","best_fixed_wins","best_fixed_mean"]
    print(totals[totals.panel.eq("six")][cols].round(2).to_string(index=False))
    print(pooled[pooled.panel.eq("six")].round(2).to_string(index=False))
