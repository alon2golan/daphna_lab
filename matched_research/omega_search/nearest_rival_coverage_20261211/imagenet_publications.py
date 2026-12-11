"""Pair the same official-test ImageNet50 cosine scores with further released orders."""
import json
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parent


def main():
    bank = ROOT / "imagenet50"
    source = ROOT.parent / "consensus_target_20261211" / "imagenet50"
    original = json.loads((source / "typiclust_audit.json").read_text())
    geometry = json.loads((bank / "order_audit.json").read_text())
    assert original["seed"] == 0 and original["features_sha256"] == geometry["feature_sha256"]
    assert original["eligible_sha256"] == geometry["eligible_sha256"]
    pairs = pd.read_csv(bank / "one_nn_paired.csv").query("condition == 'clean'")
    latest = source / "paper_all_nn.csv"
    paper = pd.read_csv(latest if latest.exists() else source / "paper_nn.csv")
    paper = paper.query("split == 'official_test' and metric == 'overall'")
    for method in ("maxherding", "probcover", "uherding", "pc_calibrated", "npc"):
        control = pairs[pairs.reference.eq(method)].merge(paper[paper.reference.eq(method)], on="budget", validate="one_to_one")
        assert len(control) == 14 and (control.one_nn_reference - control.reference_accuracy).abs().max() < .00001
    candidate = pairs[pairs.reference.eq("maxherding")][["bank", "budget", "seed", "annotation_sha256", "one_nn_candidate"]]
    labels = ["typiclust", "released_uherding", "best_all_published"]
    extra = paper[paper.reference.isin(labels)].merge(candidate, on="budget", validate="many_to_one")
    extra["delta_pp"] = (extra.one_nn_candidate - extra.reference_accuracy).round(6)
    cols = ["bank", "budget", "seed", "annotation_sha256", "reference", "winner", "one_nn_candidate", "reference_accuracy", "delta_pp"]
    extra[cols].to_csv(bank / "paper_clean_paired.csv", index=False, float_format="%.6f")


if __name__ == "__main__":
    main()
