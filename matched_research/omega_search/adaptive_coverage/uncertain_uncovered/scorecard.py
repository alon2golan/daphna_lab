"""Generate complete original-pool per-budget and per-condition candidate contrasts."""
from pathlib import Path

import pandas as pd


HERE = Path(__file__).resolve().parent
STUDY = HERE.parent
ARMS = ("outer_bootstrap_support", "inner_bootstrap_support")
REQUIRED = ("maxherding", "uherding", "bootstrap")
WITH_RELEASED_U = ("maxherding", "released_uherding_byol", "bootstrap")
EXTRAS = ("uncovered_support", "probcover", "released_uherding_byol", "npc", "weighted_npc")
KEYS = ["condition", "annotation_sha256", "seed", "budget"]


def summary():
    inputs = [
        (STUDY.parent/"results/accuracy.csv", REQUIRED),
        (STUDY/"support/accuracy.csv", ("uncovered_support",)),
        (STUDY.parent/"all_label/probcover_native.csv", ("probcover",)),
        (STUDY/"published_uherding/accuracy.csv", ("released_uherding_byol",)),
        (STUDY/"published_npc/accuracy.csv", ("npc", "weighted_npc")),
        (HERE/"accuracy.csv", ARMS),
    ]
    frames = []
    for path, methods in inputs:
        frame = pd.read_csv(path)
        frames.append(frame[frame.method.isin(methods)])
    data = pd.concat(frames, ignore_index=True)
    if not data.seed.eq(0).all() or data.groupby("condition").annotation_sha256.nunique().ne(1).any():
        raise ValueError("Different endpoint seeds or paired training annotations")
    warm = data[(data.budget==100) & data.method.isin((*ARMS,*REQUIRED,"uncovered_support"))]
    if warm.groupby("condition").membership_key.nunique().ne(1).any():
        raise ValueError("The original warm start differs")
    table = data[data.budget>=400].set_index(KEYS+["method"])[["mlp","one_nn"]].unstack()
    if len(table) != 170 or table.isna().any().any():
        raise ValueError("The original 17-budget native candidate study is incomplete")
    result = []
    for metric in ("mlp","one_nn"):
        for arm in (*ARMS, "uncovered_support"):
            score = table[metric]
            refs = [a for a in (*REQUIRED,*EXTRAS,*ARMS) if a != arm]
            diff = score[refs].rsub(score[arm],axis=0)
            for condition in [*sorted(data.condition.unique()),"all_ten"]:
                part = diff if condition=="all_ten" else diff.xs(condition,level="condition")
                gains = part.mean()
                strict = (part>1e-7).sum()
                accuracy = score[arm] if condition=="all_ten" else score[arm].xs(condition,level="condition")
                row = dict(method=arm,metric=metric,condition=condition,budgets=len(part),
                           accuracy=accuracy.mean(),joint_wins=(part[list(REQUIRED)]>1e-7).all(axis=1).sum(),
                           joint_with_released_u=(part[list(WITH_RELEASED_U)]>1e-7).all(axis=1).sum())
                for reference in refs:
                    row[reference+"_gain_pp"] = gains[reference]
                    row[reference+"_wins"] = strict[reference]
                if condition!="all_ten":
                    row["passes_each"] = all(gains[ref]>=0.5-1e-10 and strict[ref]>=14 for ref in REQUIRED)
                    row["passes_joint"] = row["passes_each"] and row["joint_wins"]>=14
                    row["passes_each_with_released_u"] = all(gains[ref]>=0.5-1e-10 and strict[ref]>=14 for ref in WITH_RELEASED_U)
                result.append(row)
    pd.DataFrame(result).to_csv(HERE/"scorecard.csv",index=False,float_format="%.6f")
    print(len(result), "complete paired condition and all-grid summaries")


if __name__=="__main__":
    summary()
