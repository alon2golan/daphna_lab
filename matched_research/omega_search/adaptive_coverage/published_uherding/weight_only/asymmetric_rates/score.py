"""Apply frozen discovery gate and pair additional rates with the existing fixed conditions."""
import argparse

import numpy as np
import pandas as pd

import design as d

KEY = ["scope", "replicate", "seed", "condition", "budget", "annotation_sha256", "noise_draw"]
PAIRS = [(d.H, d.MARGIN), (d.H, d.UNIT), (d.UNIT, d.MARGIN)]
EXISTING = ("clean", "cifar100n", "asym40")
ALL = (*EXISTING, *d.CASES)


def discovery_gate():
    wanted = ["asym20", "asym30", "asym40", "asym50"]
    data = pd.concat([pd.read_csv(d.ROOT.parent / "five_budget_accuracy.csv"), pd.read_csv(d.ROOT.parents[1] / "accuracy.csv")])
    data = data[data.budget.isin(d.FIVE) & data.condition.isin(wanted)]
    if not data.seed.eq(0).all() or data.groupby("condition").annotation_sha256.nunique().ne(1).any():
        raise ValueError("Discovery refers to incompatible inputs")
    wide = data.pivot(index=["condition", "budget"], columns="method", values="mlp")
    expected = pd.MultiIndex.from_product([wanted, d.FIVE], names=["condition", "budget"])
    wide = wide.reindex(index=expected, columns=d.METHODS)
    if wide.isna().any().any():
        raise ValueError("The original paper-matched asymmetric screen is still incomplete")
    answer = []
    for case, group in wide.groupby(level="condition"):
        for ref in (d.MARGIN, d.UNIT):
            delta = (group[d.H] - group[ref]).round(6)
            wins = int(delta.gt(0).sum())
            answer.append(dict(condition=case, reference=ref, gain_pp=delta.mean(), wins=wins,
                               budgets=5, passes=bool(delta.mean() >= .5 - 1e-10 and wins >= 4)))
    decision = pd.DataFrame(answer)
    decision.to_csv(d.ROOT / "original_gate.csv", index=False, float_format="%.6f")
    if not decision.passes.all():
        raise ValueError("The registered original asymmetric screen failed; skip the six new acquisitions")
    print(decision.to_string(index=False))


def read(path):
    return pd.read_csv(path, dtype={"noise_draw": str}, keep_default_na=False)


def data(metric_file, partial):
    sources = []
    files = [(d.ROOT / ("new_" + metric_file), "new-rate", d.CASES),
             (d.ROOT.parent / "confirmation" / metric_file, "existing-five-budget", EXISTING),
             (d.ROOT.parents[1] / "confirmation" / metric_file, "existing-five-budget", EXISTING)]
    for path, source, cases in files:
        if partial and not path.is_file():
            continue
        part = read(path)
        selected = part[part.scope.eq("five") & part.condition.isin(cases)].copy()
        sources.append(selected.assign(source=source))
    table = pd.concat(sources, ignore_index=True)
    expected = pd.MultiIndex.from_product([d.HEADS, ALL, d.METHODS, d.FIVE], names=["seed", "condition", "method", "budget"])
    seen = table.set_index(expected.names).index
    if not seen.is_unique or len(seen.difference(expected)) or (not partial and len(seen) != 180):
        raise ValueError("Unexpected or missing study rows")
    if not (table.seed.map({101:1, 202:2}) == table.replicate).all():
        raise ValueError("Held-out evaluation seed does not match the fold")
    for (head, case), g in table.groupby(["seed", "condition"]):
        if g.annotation_sha256.nunique() != 1:
            raise ValueError("Three arms did not receive the same observations")
        if case in d.CASES and (not g.annotation_sha256.eq(d.HASHES[head, case]).all() or not g.noise_draw.eq(str(d.DRAWS[head])).all()):
            raise ValueError("Changed fresh annotation vector")
        if case == "cifar100n" and not g.annotation_sha256.eq(d.HUMAN_SHA).all():
            raise ValueError("Changed human annotations")
    expected_vectors = {c: (1 if c in ("clean", "cifar100n") else 2) for c in ALL}
    for case, group in table.groupby("condition"):
        expected_count = 1 if expected_vectors[case] == 1 else group.seed.nunique()
        if group.annotation_sha256.nunique() != expected_count:
            raise ValueError("Fixed/synthetic vectors have wrong replication structure")
    return table


def score(partial=False):
    native = data("accuracy.csv", partial)
    nn = data("one_nn.csv", partial)
    check = native.merge(nn, on=[*KEY, "method", "source", "membership_key"], validate="one_to_one", suffixes=("_native", "_cpu"))
    if len(check) != len(native):
        raise ValueError("MLP rows do not match independently replayed 1NN memberships")
    np.testing.assert_allclose(check.one_nn_cpu, check.one_nn_native, atol=.0200001, rtol=0)
    native.to_csv(d.ROOT / "accuracy.csv", index=False)
    nn.to_csv(d.ROOT / "one_nn.csv", index=False)
    stats, curves = [], []
    for metric, table in (("mlp", native), ("one_nn", nn)):
        wide = table.pivot(index=KEY, columns="method", values=metric).reindex(columns=d.METHODS)
        if not partial and (len(wide) != 60 or wide.isna().any().any()):
            raise ValueError("Unpaired metrics")
        wide = wide.dropna()
        for (fold, case), g in wide.groupby(level=["replicate", "condition"]):
            if len(g) != 5:
                if partial:
                    continue
                raise ValueError("Incomplete five-budget cell")
            joint = int((g[d.H].gt(g[d.MARGIN]) & g[d.H].gt(g[d.UNIT])).sum())
            for arm, ref in PAIRS:
                z = (g[arm] - g[ref]).round(6)
                wins = int(z.gt(0).sum())
                stats.append(dict(metric=metric, scope="five", fold=fold, condition=case, method=arm, reference=ref,
                                  accuracy=g[arm].mean(), reference_accuracy=g[ref].mean(), gain_pp=z.mean(), wins=wins,
                                  ties=int(z.eq(0).sum()), budgets=5, passes=bool(z.mean() >= .5 - 1e-10 and wins >= 4),
                                  simultaneous_wins=joint if arm == d.H else None))
                for k, delta in z.items():
                    curves.append(dict(zip(KEY, k), metric=metric, method=arm, reference=ref,
                                       accuracy=g.loc[k, arm], reference_accuracy=g.loc[k, ref], gain_pp=delta))
    if not stats:
        return
    summary = pd.DataFrame(stats)
    summary.to_csv(d.ROOT / "paired_summary.csv", index=False, float_format="%.6f")
    pd.DataFrame(curves).to_csv(d.ROOT / "paired_cells.csv", index=False, float_format="%.6f")
    gates = summary[summary.method.eq(d.H)].groupby(["metric", "condition"]).agg(
        tests=("passes", "size"), passes_both_refs_both_folds=("passes", "all")).reset_index()
    if not partial and not gates.tests.eq(4).all():
        raise ValueError("A rate does not have two references across each of two folds")
    gates = gates[gates.tests.eq(4)]
    gates.to_csv(d.ROOT / "decisions.csv", index=False)
    print(gates.to_string(index=False))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--original-gate", action="store_true")
    parser.add_argument("--partial", action="store_true")
    args = parser.parse_args()
    discovery_gate() if args.original_gate else score(args.partial)
