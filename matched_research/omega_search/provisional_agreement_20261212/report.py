"""Pair native and nearest-neighbor readouts only with identical bank, budget and annotation."""
from pathlib import Path
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent
KEY = ["bank", "condition", "budget", "seed", "annotation_sha256"]
CORE = ["maxherding", "uherding", "probcover"]
PAPERS = [*CORE, "released_uherding", "pc_calibrated", "typiclust", "npc_original", "weighted_npc_original"]
SCREEN = [100,400,800,1400]
METRICS = ["mlp","one_nn"]


def report(folder=ROOT, parents=None):
    if parents is None:
        parents = {"agreement_max":"maxherding", "agreement_pc":"probcover"}
    controls = pd.read_csv(folder.parent / "graph_variance_weight_20261211/accuracy.csv")
    raw = []
    for bank in ("byol", "simclr", "imagenet50"):
        bankdir = folder / bank
        first = bankdir / "candidate_nn.csv"
        if not first.is_file():
            continue
        scores = pd.read_csv(first)
        assert set(scores.method) == set(parents) and set(scores.bank) == {bank}
        assert scores.seed.eq(0).all() and scores.test_count.eq(2500 if bank == "imagenet50" else 10000).all()
        numbers = scores.groupby(["method","condition"]).budget.agg(list)
        assert all(sorted(x)==list(range(100,1401,100)) for x in numbers)
        assert len(numbers)==len(parents)*(9 if bank=="imagenet50" else 10)
        fits = sorted((bankdir / "native").glob("*.csv"))
        if fits:
            native = pd.concat([pd.read_csv(f) for f in fits], ignore_index=True)
            cols = ["method",*KEY,"membership_key","test_count"]
            assert not native.duplicated(cols).any()
            joined = scores.merge(native[cols+["mlp"]], how="left", on=cols, validate="one_to_one")
            assert joined.mlp.count()==len(native) and native.mlp.between(0,100).all()
            scores = joined
        else:
            scores["mlp"] = np.nan
        raw.append(scores)
    if not raw:
        return
    scores = pd.concat(raw, ignore_index=True)
    assert not scores.duplicated(KEY+["method"]).any()
    scores.to_csv(folder/"accuracy.csv",index=False,float_format="%.6f")
    results = []
    for metric in METRICS:
        panel = controls.pivot(index=KEY,columns="method",values=metric)
        for name, group in scores.groupby("method"):
            cand = group.set_index(KEY)[metric].dropna()
            matched = panel.loc[cand.index]
            for ref, names in {**{m:[m] for m in PAPERS}, "best_three":CORE, "best_eight":PAPERS}.items():
                best = matched[names].dropna()
                if best.empty:
                    continue
                hit = best.max(axis=1)
                part = hit.rename("reference_accuracy").to_frame()
                part["candidate_accuracy"] = cand.reindex(part.index)
                part["delta_pp"] = (part.candidate_accuracy-part.reference_accuracy).round(6)
                part["winning_reference"] = best.idxmax(axis=1)
                part["metric"], part["candidate"], part["reference"] = metric, name, ref
                results.append(part.reset_index())
    pairs = pd.concat(results, ignore_index=True)
    pairs.to_csv(folder/"paired.csv",index=False,float_format="%.6f")
    pairs["regime"] = pairs.condition.str.replace(r'^(a?sym)\d+$', r'\1', regex=True)
    keys = ["candidate","reference","metric","bank"]
    def stats(frame, groups):
        return frame.groupby(groups).delta_pp.agg(cells="size", wins=lambda s:(s>0).sum(), mean_pp="mean").reset_index()
    stats(pairs, keys+["regime"]).to_csv(folder/"summary.csv",index=False,float_format="%.6f")
    checks = stats(pairs[pairs.metric.eq("mlp") & pairs.reference.eq("best_three") & pairs.budget.isin(SCREEN)],keys+["condition"])
    checks["passes_screen"]=(checks.cells==4)&(checks.wins>=3)&(checks.mean_pp>=.5)
    checks.to_csv(folder/"conditions.csv",index=False,float_format="%.6f")
    print(scores.groupby("bank")[METRICS].count().to_string())
    print(checks[checks.passes_screen].round(2).to_string(index=False))


if __name__ == "__main__":
    report()
