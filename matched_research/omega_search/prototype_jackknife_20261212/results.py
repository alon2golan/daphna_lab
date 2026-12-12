"""Publish complete-condition summaries and verify all 1,400-label trajectories."""
import hashlib
import numpy as np
import pandas as pd

from orders import CASES, METHODS, ROOT, checked_inputs


def summary():
    data = pd.read_csv(ROOT / "accuracy.csv")
    pairs = pd.read_csv(ROOT / "paired.csv")
    assert len(data) == 360 and data.metric.eq("mlp").sum() == 80
    assert len(pairs) == 1620
    ids, cases = checked_inputs()
    digest_rows = []
    for case in CASES:
        for method in METHODS:
            with np.load(ROOT / "orders" / f"{case}_{method}.npz") as f:
                choices, rows, observed = f["local"], f["rows"], f["known"]
            assert len(np.unique(choices)) == 1400 and len(choices) == 1400
            np.testing.assert_array_equal(ids[choices], rows)
            np.testing.assert_array_equal(observed, cases[case][2][choices])
            digest_rows.append(dict(condition=case, draw=cases[case][0], method=method, budget=1400,
                annotation_sha256=cases[case][1],
                selected_rows_sha256=hashlib.sha256(rows.astype("<i8").tobytes()).hexdigest()))
    pd.DataFrame(digest_rows).to_csv(ROOT / "order_hashes.csv", index=False)
    regimes = {"Clean":["clean"], "Symmetric 20–50%":[f"sym{x}" for x in (20,30,40,50)],
               "Asymmetric 20–50%":[f"asym{x}" for x in (20,30,40,50)], "CIFAR-100N":["cifar100n"]}
    references = ["maxherding","best_three","prototype_margin"]
    overall = []
    for regime, conditions in regimes.items():
        block = pairs[pairs.condition.isin(conditions)]
        for (method, reference, metric), cells in block.groupby(["method", "reference", "metric"]):
            expected = len(conditions) * (4 if metric == "mlp" else 14)
            assert len(cells) == expected
            overall.append(dict(regime=regime, method=method, reference=reference, metric=metric,
                                comparisons=len(cells), wins=int(cells.delta_pp.gt(0).sum()),
                                ties=int(cells.delta_pp.eq(0).sum()), mean_pp=cells.delta_pp.mean()))
    out = pd.DataFrame(overall)
    out.to_csv(ROOT / "regimes.csv", index=False, float_format="%.6f")
    def entry(regime, method, ref, metric):
        r = out[(out.regime==regime)&(out.method==method)&(out.reference==ref)&(out.metric==metric)].iloc[0]
        return f"{r.wins}/{r.comparisons}, {r.mean_pp:+.2f}"
    lines = ["# Prototype-deletion MaxHerding on full CIFAR-100 SimCLR", "",
        "Both methods started with the original 100 MaxHerding images. Thereafter each ran its own complete acquisition to 1,400. Only the target weight changed. Jackknife counts how many individual label deletions change the target's predicted class. Its matched ablation weights the same class-prototype predictions by their top-two cosine margin. All 20 orders, 80 original 300-epoch classifier scores and 280 raw cosine 1NN scores are complete.", "",
        "Each entry is strict wins / comparisons and mean accuracy gain in percentage points. The best-three reference is the highest of ordinary MaxHerding, classifier U-Herding and fixed ProbCover at each matched budget. The MLP budgets are 100, 400, 800 and 1,400. The 1NN evaluation covers all 14 budgets.", "",
        "| Setting | Jackknife vs Max, MLP | Jackknife vs best three, MLP | Jackknife vs matched margin, MLP | Margin vs best three, MLP | Jackknife vs best three, 1NN |",
        "|---|---:|---:|---:|---:|---:|"]
    for regime in regimes:
        parts = [entry(regime,"jackknife",reference,"mlp") for reference in references]
        parts += [entry(regime,"prototype_margin","best_three","mlp"),entry(regime,"jackknife","best_three","one_nn")]
        lines.append("| " + " | ".join([regime,*parts]) + " |")
    gate = []
    for case in CASES:
        block = pairs[(pairs.method=="jackknife") & (pairs.condition==case) & (pairs.metric=="mlp")]
        core = block[block.reference=="best_three"]
        margin = block[block.reference=="prototype_margin"]
        passed = (core[core.budget>100].delta_pp.gt(0).all() and core.delta_pp.mean() >= .5
                  and margin.delta_pp.mean() > 0)
        if passed:
            gate.append(case)
    lines.extend(["", f"{len(gate)}/10 individual conditions cleared the native effect and matched-margin criteria."
                  + (" Passing conditions: "+", ".join(gate)+"." if gate else " This candidate stops at the CIFAR screen."),
        "", "The clean candidate retained 365 of the 1,400 original MaxHerding images. At 1,300 labels, 57.7% of clean targets received zero weight because deleting one labeled image never changed their prototype prediction. Ordinary MaxHerding already covered all 100 true classes by 400 labels. The jackknife set represented 98 at 400 and 99 at 1,400. These true classes were inspected only after acquisition. The four synthetic rates in each family have nested noise draws. All budgets share the official test images.",
        "", "[Method and protocol](PROTOCOL.md) · [Paired budget scores](paired.csv) · [Original-classifier and 1NN summaries](regimes.csv) · [Order certificates](order_hashes.csv) · [Real-data brute-force checks](real_deletion_checks.csv)"])
    (ROOT/"RESULTS.md").write_text("\n".join(lines)+"\n")
    print(out[(out.method=="jackknife") & (out.reference=="best_three")].to_string(index=False))


if __name__ == "__main__":
    summary()
