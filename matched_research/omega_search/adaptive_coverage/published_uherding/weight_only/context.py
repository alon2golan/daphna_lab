"""Compare released H with external acquisitions using the same evaluation head."""
from pathlib import Path

import pandas as pd


HERE = Path(__file__).resolve().parent
STUDY = HERE.parents[1]
SUPPORT = "released_uherding_support"
LAB = ["maxherding", "uherding", "bootstrap"]
KEY = ["replicate", "condition", "budget", "seed", "annotation_sha256"]
FIVE = (400, 800, 1200, 1600, 2000)
LONG = tuple(range(400, 2001, 100))


def read(path, methods):
    data = pd.read_csv(path)
    if not set(methods).issubset(data.method):
        raise ValueError(f"Missing reference in {path}")
    return data[data.method.isin(methods)].copy()


def original(metric):
    name = "accuracy.csv" if metric == "mlp" else "one_nn.csv"
    src = [
        read(HERE / name, [SUPPORT]),
        read(HERE.parent / "accuracy.csv", ["released_uherding_byol"]),
        read(STUDY.parent / "results/accuracy.csv", [*LAB, "js"]),
        read(STUDY.parent / "all_label/probcover_native.csv", ["probcover"]),
        read(STUDY / "published_npc/accuracy.csv", ["npc", "weighted_npc"]),
        read(STUDY / "support/accuracy.csv", ["uncovered_support"]),
    ]
    return pd.concat(src, ignore_index=True).assign(replicate=0, scope="original")


def fresh(metric):
    name = "accuracy.csv" if metric == "mlp" else "one_nn.csv"
    data = read(HERE / "confirmation" / name, [SUPPORT])
    long = read(STUDY.parent / "backup_consensus/asym40_validation/accuracy.csv", LAB)
    long = long[long.condition.eq("asym40")].copy()
    long["replicate"] = pd.to_numeric(long.noise_draw).map({20261231: 1, 20270101: 2})
    if long.replicate.isna().any():
        raise ValueError("Unexpected full-curve annotation draw")
    return pd.concat([data, long.assign(scope="primary"),
                      read(STUDY / "density/confirmation" / name, LAB).assign(scope="five"),
                      read(STUDY / "published_uherding/confirmation" / name, ["released_uherding_byol"]),
                      read(STUDY / "fresh_probcover" / name, ["probcover"]),
                      read(STUDY / "support_confirmation" / name, ["uncovered_support"])], ignore_index=True)


def summarize(raw, metric, phase):
    # External selectors buy their own first batches. Pair individual evaluations
    # on the same fold, seed, data, complete annotation vector and label budget.
    keys = ["scope", *KEY]
    selected = raw[raw.method.eq(SUPPORT) & raw.budget.ge(400)].dropna(subset=[metric])
    if selected.duplicated(keys).any() or set(selected.seed) - {0, 101, 202}:
        raise ValueError("Unexpected candidate row or seed")
    paired = selected[keys + [metric]].merge(raw[~raw.method.eq(SUPPORT)], on=keys, validate="one_to_many",
                                             suffixes=("_candidate", "_ref"))
    refs = sorted(set(raw.method) - {SUPPORT})
    if len(paired) != len(selected) * len(refs) or paired.duplicated(keys + ["method"]).any():
        raise ValueError("Missing or duplicated external reference")
    if phase == "fresh":
        two = raw[raw.method.eq(SUPPORT)][keys + ["noise_draw"]].merge(
            raw[~raw.method.eq(SUPPORT)][keys + ["noise_draw", "method"]], on=keys, validate="one_to_many")
        left, right = pd.to_numeric(two.noise_draw_x), pd.to_numeric(two.noise_draw_y)
        fixed_labels = two.condition.isin(["clean", "cifar100n"])
        if (not left.isna().eq(fixed_labels).all()
                or not left.fillna(-1).eq(right.fillna(-1)).all()):
            raise ValueError("Fresh annotation identifiers disagree")
    paired["gain"] = (paired[metric + "_candidate"] - paired[metric + "_ref"]).round(6)
    rows = []
    for (scope, fold, condition), cell in paired.groupby(["scope", "replicate", "condition"]):
        wide = cell.pivot(index="budget", columns="method", values="gain")
        for window, budgets in (("five", FIVE), ("full", LONG)):
            if (window == "five" and scope == "primary") or (window == "full" and scope == "five"):
                continue
            if not set(budgets).issubset(wide.index):
                continue
            compare = wide.loc[list(budgets)]
            joint = int(compare[LAB].gt(0).all(axis=1).sum())
            for ref in refs:
                gain = compare[ref]
                rows.append(dict(panel=phase, scope=scope, window=window, replicate=int(fold), condition=condition,
                                 metric=metric, reference=ref, gain_pp=gain.mean(), wins=int(gain.gt(0).sum()),
                                 ties=int(gain.eq(0).sum()), budgets=len(gain), joint_lab_wins=joint))
    return rows


if __name__ == "__main__":
    for phase, directory, loader in (("original", HERE, original), ("fresh", HERE / "confirmation", fresh)):
        rows = []
        for metric, name in (("mlp", "accuracy.csv"), ("one_nn", "one_nn.csv")):
            if (directory / name).is_file():
                rows.extend(summarize(loader(metric), metric, phase))
        if rows:
            pd.DataFrame(rows).to_csv(directory / "context_summary.csv", index=False, float_format="%.6f")
