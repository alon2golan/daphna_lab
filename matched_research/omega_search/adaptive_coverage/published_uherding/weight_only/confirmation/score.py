"""Join all three published-code arms on exact draw, classifier, fold and budget."""
from pathlib import Path

import numpy as np
import pandas as pd


ROOT = Path(__file__).resolve().parent
KEY = ["scope", "replicate", "seed", "condition", "budget", "annotation_sha256", "noise_draw"]
H, UNIT, U = "released_uherding_support", "released_uherding_unit", "released_uherding_byol"


def main():
    data = pd.read_csv(ROOT/"accuracy.csv")
    nn = pd.read_csv(ROOT/"one_nn.csv")
    native = pd.read_csv(ROOT.parents[1]/"confirmation/accuracy.csv")
    if len(data) != 140 or len(nn) != 140 or len(native) != 70:
        raise ValueError("Expected two sets of 70 fresh fits and 70 published reference fits")
    check = data.merge(nn, on=[*KEY, "method", "membership_key"], validate="one_to_one")
    if len(check) != 140:
        raise ValueError("Fresh native fits and separate 1NN replays were not matched")
    np.testing.assert_allclose(check.one_nn_x, check.one_nn_y, atol=.02000001, rtol=0)
    all_rows = pd.concat([data, native], ignore_index=True)
    cold = all_rows[all_rows.budget.eq(100)]
    if len(cold) != 6 or cold.groupby(["replicate", "condition"]).membership_key.nunique().ne(1).any():
        raise ValueError("The three released selectors had different first purchases")
    estimates = []
    curves = []
    for metric in ("mlp", "one_nn"):
        wide = all_rows[all_rows.budget.ge(400)].pivot(index=KEY, columns="method", values=metric)
        if len(wide) != 64 or wide[[H, UNIT, U]].isna().any().any():
            raise ValueError("Incomplete source-matched cells")
        for (scope, fold, condition), group in wide.groupby(level=["scope", "replicate", "condition"]):
            expected = tuple(range(400, 2001, 100)) if scope == "primary" else (400, 800, 1200, 1600, 2000)
            if tuple(sorted(group.index.get_level_values("budget"))) != expected:
                raise ValueError("Unexpected evaluation checkpoints")
            for candidate, ref in [(H, U), (H, UNIT), (UNIT, U)]:
                d = (group[candidate]-group[ref]).round(6)
                for key, gain in d.items():
                    curves.append(dict(zip(KEY, key), metric=metric, method=candidate, reference=ref,
                                       accuracy=group.loc[key, candidate], reference_accuracy=group.loc[key, ref], gain_pp=gain))
                wins = int(d.gt(0).sum())
                estimates.append(dict(metric=metric, scope=scope, fold=fold, condition=condition, method=candidate,
                                      reference=ref, accuracy=group[candidate].mean(), reference_accuracy=group[ref].mean(),
                                      gain_pp=d.mean(), wins=wins, ties=d.eq(0).sum(), budgets=len(d),
                                      passes=d.mean() >= .5-1e-9 and wins >= (14 if scope == "primary" else 4)))
    summary = pd.DataFrame(estimates)
    summary.to_csv(ROOT/"paired_summary.csv", index=False, float_format="%.6f")
    pd.DataFrame(curves).to_csv(ROOT/"paired_cells.csv", index=False, float_format="%.6f")
    primary = summary[summary.method.eq(H) & summary.metric.eq("mlp")]
    print(primary.groupby(["scope", "condition"]).passes.all().to_string())


if __name__ == "__main__":
    main()
