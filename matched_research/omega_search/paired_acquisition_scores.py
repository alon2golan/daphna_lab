"""Pair each measured acquisition against complete reference panels at the same checkpoint."""
from pathlib import Path

import pandas as pd

CORE = ["maxherding", "uherding", "probcover"]
PAPERS = [*CORE, "released_uherding", "pc_calibrated", "typiclust", "npc_original", "weighted_npc_original"]
KEY = ["bank", "condition", "budget", "seed", "annotation_sha256"]
METRICS = ["mlp", "one_nn"]


def write(frame, dest):
    dest = Path(dest)
    pending = dest.with_suffix(".pending")
    frame.to_csv(pending, index=False, float_format="%.6f")
    pending.replace(dest)


def compare(scores, paper_controls, candidates, own_controls):
    key = KEY + (["draw"] if "draw" in scores.columns else [])
    controls = paper_controls[paper_controls.method.isin(PAPERS)]
    assert not scores.duplicated(key + ["method"]).any()
    assert not controls.duplicated(key + ["method"]).any()
    references = {**{s: [s] for s in PAPERS}, "best_three": CORE, "best_eight": PAPERS}
    result = []
    for metric in METRICS:
        a = scores.pivot(index=key, columns="method", values=metric)
        b = controls.pivot(index=key, columns="method", values=metric)
        assert a.index.isin(b.index).all(), "Missing matching reference data or annotation digest"
        panel = a.join(b)
        for name in candidates:
            if name not in a:
                continue
            for ref, members in {**references, **{m: [m] for m in own_controls.get(name, [])}}.items():
                if not set(members) <= set(panel.columns):
                    continue
                x = panel[[name, *members]].dropna()
                if x.empty:
                    continue
                base = x[members].max(axis=1)
                result.append(pd.DataFrame(dict(candidate_accuracy=x[name], reference_accuracy=base,
                    delta_pp=(x[name]-base).round(6), winning_reference=x[members].idxmax(axis=1)
                    )).reset_index().assign(candidate=name, reference=ref, metric=metric))
    return pd.concat(result, ignore_index=True) if result else pd.DataFrame()


def summarize(pairs):
    return pairs.assign(regime=pairs.condition.str.replace(r"^(a?sym)\d+$", r"\1", regex=True)).groupby(
        ["bank", "regime", "candidate", "reference", "metric"]).delta_pp.agg(
        cells="size", wins=lambda s: (s > 0).sum(), ties=lambda s: (s == 0).sum(), mean_pp="mean").reset_index()
