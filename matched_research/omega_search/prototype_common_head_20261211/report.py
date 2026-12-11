"""Match native labels exactly before comparing acquisition and readout changes."""
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent
KEY = ["bank","condition","budget","seed","annotation_sha256"]
METHODS = ["maxherding","uherding","released_uherding","typiclust","probcover","pc_calibrated"]


def report():
    primary = pd.read_csv(ROOT.parent/"prototype_maxherding_20261211/paired.csv")
    primary = primary[primary["sample"].eq("official_test") & primary.reference.eq("best_available")]
    extra_file = ROOT.parent/"prototype_diffusion_control_20261211/paired.csv"
    graph = pd.read_csv(extra_file) if extra_file.is_file() else None
    published = pd.read_csv(ROOT.parent/"prototype_paper_controls_20261211/accuracy.csv")
    parts = []
    for bank, n in [("byol",84),("simclr",84),("imagenet50",70)]:
        raw = pd.read_csv(ROOT/bank/"accuracy.csv")
        assert len(raw) == n*6 and set(raw.method) == set(METHODS)
        archive = pd.read_csv(ROOT.parent/f"adaptive_coverage/split_20261208/exports/{bank}/accuracy.csv").assign(bank=bank)
        refs = pd.concat([archive[archive.method.isin(["maxherding","uherding","probcover"])],
                          published[published.bank.eq(bank)]])
        keys = KEY+["method","membership_key"]
        checked = raw.merge(refs[keys+["mlp"]], on=keys, validate="one_to_one", how="left")
        assert checked.mlp.notna().all()
        ceiling = primary[primary.bank.eq(bank)].set_index(KEY)
        scores = raw.pivot(index=KEY, columns="method", values="accuracy").loc[ceiling.index]
        np.testing.assert_allclose(scores.maxherding, ceiling.candidate_accuracy, atol=1e-6, rtol=0)

        def add(candidate, reference, actual, control, winner):
            data = pd.DataFrame(dict(candidate_accuracy=actual, reference_accuracy=control, winning_reference=winner))
            data["delta_pp"] = (data.candidate_accuracy-data.reference_accuracy).round(6)
            assert len(data) == n and data.notna().all().all()
            parts.append(data.reset_index().assign(candidate=candidate, reference=reference))

        for method in METHODS:
            native = checked[checked.method.eq(method)].set_index(KEY).loc[scores.index]
            add(method+"_local",method+"_native",scores[method],native.mlp,method+"_native")
            add(method+"_local","best_available",scores[method],ceiling.reference_accuracy,ceiling.winning_reference)
        others = scores.drop(columns="maxherding")
        add("maxherding_local","best_shared_head",scores.maxherding,others.max(axis=1),others.idxmax(axis=1)+"_local")
        add("min_six_local","best_available",scores.min(axis=1),ceiling.reference_accuracy,ceiling.winning_reference)
        add("min_two_herding_local","best_available",scores[["maxherding","uherding"]].min(axis=1),
            ceiling.reference_accuracy,ceiling.winning_reference)
        if graph is not None:
            strict = graph[graph.bank.eq(bank) & graph.draw.eq(0) & graph.reference.eq("best_including_diffusion")].set_index(KEY).reindex(scores.index)
            if strict.reference_accuracy.notna().all():
                assessed = scores.assign(min_six=scores.min(axis=1),min_two_herding=scores[["maxherding","uherding"]].min(axis=1))
                for method in assessed:
                    add(method+"_local","best_including_diffusion",assessed[method],strict.reference_accuracy,strict.winning_reference)
    paired = pd.concat(parts, ignore_index=True)
    paired.to_csv(ROOT/"paired.csv", index=False, float_format="%.6f")
    summary = paired.groupby(["bank","candidate","reference","condition"]).delta_pp.agg(
        budgets="count", wins=lambda x: x.gt(0).sum(), ties=lambda x: x.eq(0).sum(), mean_pp="mean").reset_index()
    summary.to_csv(ROOT/"summary.csv",index=False,float_format="%.6f")


if __name__ == "__main__":
    report()
