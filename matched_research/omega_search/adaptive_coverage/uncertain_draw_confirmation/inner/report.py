"""Evaluate the frozen independent-curve and component criteria for inner 1+u."""
from pathlib import Path

import pandas as pd


HERE = Path(__file__).resolve().parent
STUDY = HERE.parents[1]
INNER = "inner_bootstrap_support"
HARD = "uncovered_support"
OUTER = "outer_bootstrap_support"
BASELINES = ["maxherding", "uherding", "bootstrap"]
REFS = [*BASELINES, HARD, OUTER, "probcover"]
KEYS = ["scope", "replicate", "condition", "budget", "seed", "annotation_sha256"]
SHORT = [400, 800, 1200, 1600, 2000]
LONG = list(range(400,2001,100))


def paired(metric):
    filename = "one_nn.csv" if metric == "one_nn" else "accuracy.csv"
    archives = pd.read_csv(STUDY.parent/"backup_consensus/asym40_validation/accuracy.csv")
    long = archives[archives.condition.eq("asym40") & archives.method.isin(BASELINES)].copy()
    long["scope"] = "primary"
    long["replicate"] = pd.to_numeric(long.noise_draw).map({20261231:1,20270101:2})
    five = pd.read_csv(STUDY/"density/confirmation"/filename)
    five = five[five.method.isin(BASELINES)].assign(scope="five")
    frames = [long, five, pd.read_csv(STUDY/"fresh_probcover"/filename),
              pd.read_csv(STUDY/"support_confirmation"/filename), pd.read_csv(HERE.parent/filename), pd.read_csv(HERE/filename)]
    raw = pd.concat(frames,ignore_index=True)
    start = raw[raw.scope.eq("primary") & raw.budget.eq(100) & raw.method.ne("probcover")]
    if start.groupby("replicate").membership_key.nunique().ne(1).any():
        raise ValueError("Mismatched 100 purchased annotations between the matched arms")
    if raw["replicate"].isna().any():
        raise ValueError("Unexpected annotation draw")
    data = raw[raw.budget.ge(400)].pivot(index=KEYS,columns="method",values=metric)
    if set(data) != {INNER,*REFS} or len(data) != 134 or data.isna().any().any():
        raise ValueError("Missing or mismatched seed, draw, budget or reference")
    for (scope,rep,c),part in data.groupby(level=["scope","replicate","condition"]):
        if sorted(part.index.get_level_values("budget")) != (LONG if scope == "primary" else SHORT):
            raise ValueError("Incomplete comparison curve")
    delta = data[REFS].rsub(data[INNER],axis=0).round(6)
    return data[INNER],delta


def evaluate():
    rows,checkpoints,decisions = [],[],[]
    for metric in ("mlp","one_nn"):
        accuracy, delta = paired(metric)
        checkpoints.append(delta.assign(metric=metric, inner_accuracy=accuracy).reset_index())
        per_setting = {}
        for (scope,rep,c),group in delta.groupby(level=["scope","replicate","condition"]):
            required = 14 if scope == "primary" else 4
            wins = group.gt(0).sum(); gains = group.mean()
            passed = (wins>=required) & (gains>=.5-1e-10)
            per_setting[(scope,rep,c)] = bool(passed[BASELINES].all())
            for method in REFS:
                rows.append(dict(scope=scope,replicate=rep,condition=c,metric=metric,reference=method,
                                 budgets=len(group),gain_pp=gains[method],wins=wins[method],ties=group[method].eq(0).sum(),
                                 joint_wins=group[BASELINES].gt(0).all(axis=1).sum(),passes=passed[method]))
        for name,scope in (("asym40_full","primary"),("broad","five"),("symmetric","five"),("asymmetric","five")):
            sub = delta.xs(scope,level="scope")
            conditions = sub.index.get_level_values("condition")
            if name=="broad": sub = sub[conditions != "cifar100n"]
            elif name=="symmetric": sub = sub[conditions.str.startswith("sym")]
            elif name=="asymmetric": sub = sub[conditions.str.startswith("asym")]
            names = set(sub.index.get_level_values("condition"))
            both = {c for c in names if all(per_setting[scope,rep,c] for rep in (1,2))}
            all_herding = (("clean" in both and len(both-{"clean"}) >= 6) if name == "broad" else both==names)
            gains = sub[[HARD,OUTER]].mean()
            majority = all((g[[HARD,OUTER]].mean()>0).all() and (g[[HARD,OUTER]].gt(0).sum()>len(g)/2).all()
                           for rep,g in sub.groupby(level="replicate"))
            decisions.append(dict(metric=metric,domain=name,budgets=len(sub),passing_conditions=",".join(sorted(both)),
                                  herding_replication=all_herding,placement_direction=majority,
                                  substantive_placement=majority and gains.ge(.5-1e-10).all(),
                                  mean_vs_H=gains[HARD],mean_vs_outer=gains[OUTER]))
    pd.concat(checkpoints).to_csv(HERE/"paired_cells.csv",index=False,float_format="%.6f")
    pd.DataFrame(rows).to_csv(HERE/"paired_summary.csv",index=False,float_format="%.6f")
    pd.DataFrame(decisions).to_csv(HERE/"decisions.csv",index=False,float_format="%.6f")
    print(pd.DataFrame(decisions).round(3).to_string(index=False))


if __name__ == "__main__":
    evaluate()
