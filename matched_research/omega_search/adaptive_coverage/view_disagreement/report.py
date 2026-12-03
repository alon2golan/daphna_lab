"""Prespecified five-budget neural test for the two-view disagreement weight."""
from pathlib import Path

import pandas as pd


HERE = Path(__file__).resolve().parent
STUDY = HERE.parent
KEYS = ["condition", "seed", "budget", "annotation_sha256"]
PRIMARY = "view_disagreement_support"
MATCHED = "view_ambiguity_support"
REQUIRED = ["maxherding", "uherding", "bootstrap"]
COMPONENT = ["uncovered_support", "outer_bootstrap_support", MATCHED]
BUDGETS = [400, 800, 1200, 1600, 2000]


def evaluate():
    files = [(HERE/"accuracy.csv", [PRIMARY,MATCHED]), (STUDY/"support/accuracy.csv", [COMPONENT[0]]),
             (STUDY/"uncertain_uncovered/accuracy.csv", [COMPONENT[1]]),
             (STUDY.parent/"results/accuracy.csv", REQUIRED),
             (STUDY.parent/"all_label/probcover_native.csv", ["probcover"]),
             (STUDY/"published_uherding/accuracy.csv", ["released_uherding_byol"])]
    frames = []
    for filename, arms in files:
        data = pd.read_csv(filename)
        frames.append(data[data.method.isin(arms) & data.budget.isin(BUDGETS)])
    data = pd.concat(frames, ignore_index=True)
    scores = data.pivot(index=KEYS, columns="method", values="mlp")
    if len(scores) != 50 or scores.isna().any().any() or not data.seed.eq(0).all():
        raise ValueError("Incomplete five-budget native grid or different annotation draws")
    delta = scores.drop(columns=PRIMARY).rsub(scores[PRIMARY], axis=0).round(6)
    delta.to_csv(HERE/"paired_mlp.csv")
    summary = []
    for name in [*sorted(data.condition.unique()), "all_ten"]:
        group = delta if name == "all_ten" else delta.xs(name,level="condition")
        row = dict(condition=name, budgets=len(group))
        for method in group:
            row[method+"_pp"] = group[method].mean()
            row[method+"_wins"] = int(group[method].gt(0).sum())
        if name != "all_ten":
            row["passes_three"] = bool((group[REQUIRED].mean() >= .5-1e-10).all() and (group[REQUIRED].gt(0).sum() >= 4).all())
        summary.append(row)
    summary = pd.DataFrame(summary).set_index("condition")
    summary.to_csv(HERE/"scorecard.csv",float_format="%.6f")
    settings = delta.index.get_level_values("condition")
    passed = summary.passes_three.eq(True)
    for name,mask in (("all", settings != "cifar100n"), ("symmetric", settings.str.startswith("sym")), ("asymmetric", settings.str.startswith("asym"))):
        names = settings[mask].unique()
        enough = ((bool(passed["clean"]) and passed.loc[[c for c in names if c != "clean"]].sum()>=6)
                  if name == "all" else passed.loc[names].all())
        component = delta.loc[mask,COMPONENT].mean()
        print(name, "baseline threshold", bool(enough), "component gains", component.round(3).to_dict(),
              "advance", bool(enough and component.gt(0).all()))
    print(summary.round(3).to_string())


if __name__ == "__main__":
    evaluate()
