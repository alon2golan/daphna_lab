"""Summarize the complete preregistered density confirmation from its audited CSV."""
from pathlib import Path

import pandas as pd


def paired_scores(path):
    data = pd.read_csv(path)
    keys = ["seed", "condition", "budget", "annotation_sha256"]
    arms = ["sqrt_radius_degree", "maxherding", "uherding", "bootstrap"]
    if (len(data) != 400 or set(data.method) != set(arms)
            or set(data.seed) != {101, 202}
            or set(data.budget) != {400, 800, 1200, 1600, 2000}
            or data.condition.nunique() != 10 or data.duplicated(keys + ["method"]).any()):
        raise ValueError("The preregistered grid is incomplete or has duplicate entries")
    table = data.pivot(index=keys, columns="method", values=["mlp", "one_nn"])
    if len(table) != 100 or table.isna().any().any():
        raise ValueError("All four arms must share an annotation draw in every cell")
    for metric in ("mlp", "one_nn"):
        for arm in arms[1:]:
            yield metric, arm, (table[metric][arms[0]] - table[metric][arm]).round(6)


def describe(delta):
    return f"{delta.mean():+.3f} pp; {(delta > 0).sum()} wins, {(delta == 0).sum()} ties / {len(delta)}"


if __name__ == "__main__":
    for metric, arm, delta in paired_scores(Path(__file__).with_name("accuracy.csv")):
        print(f"\n{metric}, square-root degree minus {arm}")
        print("All", describe(delta))
        print("400–800", describe(delta[delta.index.get_level_values("budget") <= 800]))
        print("1200–2000", describe(delta[delta.index.get_level_values("budget") >= 1200]))
        for level in ("condition", "seed"):
            for name, subset in delta.groupby(level=level):
                print(name, describe(subset))
        if metric == "one_nn":
            fixed = delta.index.get_level_values("condition").isin(["cifar100n", "clean"])
            repeats = delta[fixed].unstack("seed")
            if not repeats[101].equals(repeats[202]):
                raise ValueError("Repeated clean/human 1NN differences must match")
            print("Unique fixed histories", describe(delta[~(fixed & (delta.index.get_level_values("seed") == 202))]))
