"""Compare the prototype seed to full, same-draw external and matched reference panels."""
from pathlib import Path
import json

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent
FRESH = ROOT.parent / "prototype_asymmetric_20261211/fresh_simclr"
KEY = ["condition", "draw", "seed", "budget", "annotation_sha256", "test_count"]
FOUR = (100, 400, 800, 1400)
GROUPS = {"primary": ["primary", "post_blend"], "local": ["local_prior"],
          "adaptive_controls": ["uniform_prior", "pooled_count"], "constant_controls": ["half", "prior_only"],
          "cs": ["cs_matched", "cs_published"]}
ABLATIONS = ["uniform_prior", "pooled_count", "half", "prior_only", "post_blend", "local_prior"]
HEADS = ["global", "local", "simple", "parent_1nn", "diffusion"]
CORE = ["maxherding", "uherding", "probcover"]
PUBLISHED = HEADS + CORE + ["cs_matched", "cs_published"]


def build():
    parent = pd.read_csv(FRESH / "accuracy.csv").set_index(KEY)
    old = pd.read_csv(FRESH / "paired.csv")
    imported = old[old.reference.isin(["parent_1nn", *CORE, "diffusion"])].pivot(
        index=KEY, columns="reference", values="reference_accuracy")
    table = parent[["global", "local", "simple"]].join(imported)
    for file, methods in GROUPS.items():
        path = ROOT / (file + ".csv")
        if path.is_file():
            cells = pd.read_csv(path).set_index(KEY)
            if not cells.index.is_unique or not cells.membership_key.equals(parent.loc[cells.index].membership_key):
                raise ValueError(f"Bad matched image or label order for {file}")
            if file == "primary":
                cells["disagreement_pct"] = cells.prototype_graph_disagreements / 100
                head = table.loc[cells.index]
                cells["potential_gain"] = cells.correct_by_either / 100 - head[["diffusion", "global"]].max(axis=1)
                methods = [*methods, "disagreement_pct", "potential_gain"]
            table = table.join(cells[methods])
    refs = {name:[name] for name in dict.fromkeys([*PUBLISHED, *ABLATIONS])}
    refs.update(previous_external=[*HEADS, *CORE], no_mlp=[*HEADS, "cs_matched", "cs_published"],
                full_external=PUBLISHED, full_with_ablation=[*PUBLISHED, *ABLATIONS])
    candidates = [name for name in ("primary", "local_prior", "pooled_count", "half", "prior_only", "post_blend",
                                     "cs_matched", "cs_published") if name in table]
    rows = []
    for candidate in candidates:
        for ref, members in refs.items():
            if candidate in members or not set(members).issubset(table.columns):
                continue
            valid = table[[candidate, *members]].dropna()
            subset = valid[members]
            if valid.empty:
                continue
            winner = subset.idxmax(axis=1)
            ceiling = subset.max(axis=1)
            gain = (valid[candidate] - ceiling).round(6)
            rows.append(pd.DataFrame(dict(candidate=candidate, reference=ref, candidate_accuracy=valid[candidate],
                                          reference_accuracy=ceiling, winning_reference=winner, delta_pp=gain)).reset_index())
    if not rows:
        return
    pairs = pd.concat(rows, ignore_index=True)
    assert not pairs.duplicated(KEY + ["candidate", "reference"]).any()
    tabs = []
    for name, budgets in [("four", FOUR), ("fourteen", tuple(range(100, 1401, 100)))]:
        subset = pairs[pairs.budget.isin(budgets)]
        synthetic = subset[subset.condition.str.startswith(("sym", "asym"))]
        scopes = pd.concat([subset.assign(regime=subset.condition), synthetic.assign(
            regime=np.where(synthetic.condition.str.startswith("sym"), "symmetric", "asymmetric"))])
        x = scopes.groupby(["regime", "candidate", "reference"]).delta_pp.agg(
            comparisons="size", wins=lambda d:d.gt(0).sum(), ties=lambda d:d.eq(0).sum(), mean_pp="mean").reset_index()
        x["scope"] = name
        x["expected"] = x.regime.map(lambda c:len(budgets)*(4 if c in ("symmetric", "asymmetric") else 1))
        x["complete"] = x.comparisons.eq(x.expected)
        tabs.append(x)
    summary = pd.concat(tabs)
    for filename, data in [("accuracy",table.reset_index()),("paired",pairs),("summary",summary)]:
        path = ROOT / (filename+".csv")
        temp = path.with_suffix(".pending")
        data.to_csv(temp,index=False,float_format="%.6f")
        temp.replace(path)
    tested, passing = [], []
    primary = summary[summary.candidate.eq("primary") & summary.scope.eq("four") & summary.complete]
    for case in parent.index.get_level_values("condition").unique():
        panel = primary[primary.regime.eq(case)].set_index("reference")
        if {"full_external", *ABLATIONS} <= set(panel.index):
            tested.append(case)
            comp = panel.loc["full_external"]
            if comp.wins >= 3 and comp.mean_pp >= .5 and (panel.loc[ABLATIONS, "mean_pp"] > 0).all():
                passing.append(case)
    advance = "clean" in passing or any(sum(c.startswith(family) for c in passing)>=3 for family in ("sym","asym"))
    known = primary[primary.reference.eq("previous_external") & ~primary.regime.isin(["symmetric", "asymmetric"])]
    ruled_out = known.loc[known.wins.lt(3) | known.mean_pp.lt(.5), "regime"].tolist()
    impossible = ("clean" in ruled_out and all(sum(c.startswith(f) for c in ruled_out) >= 2 for f in ("sym", "asym")))
    (ROOT/"decision.json").write_text(json.dumps({"fully_tested_conditions":tested, "passing":passing,
                 "advance":bool(advance), "all_decisions_complete":len(tested)==10,
                 "cannot_pass_even_if_missing_controls_are_weaker":impossible,
                 "ruled_out_by_existing_controls":ruled_out}, indent=2)+"\n")


if __name__ == "__main__":
    build()
