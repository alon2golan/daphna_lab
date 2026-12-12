"""Match the eight requested systems by bank, draw, labels, seed and budget."""
from pathlib import Path

import pandas as pd

HERE = Path(__file__).resolve().parent
DATA = HERE.parent / "matched_research/omega_search"
KEY = ["bank", "draw", "condition", "budget", "seed", "annotation_sha256"]
BASE = ["maxherding", "uherding", "probcover"]
ORIGINAL = ["byol", "simclr", "imagenet50"]


def collect():
    parts = []

    def add(frame, value, method=None):
        frame = frame.copy()
        if "draw" not in frame:
            frame["draw"] = 0
        if method:
            frame["method"] = method
        frame["accuracy"] = frame[value]
        parts.append(frame[KEY + ["method", "accuracy"]].dropna(subset=["accuracy"]))

    # The split exports' "npc" arm uses all labels and an MLP. Only the archived
    # Framework 2 runs below supply the Netta NPC curve.
    for path in sorted((DATA / "adaptive_coverage/split_20261208/exports").glob("*/accuracy.csv")):
        rows = pd.read_csv(path).assign(bank=path.parent.name)
        add(rows[rows.method.isin([*BASE, "uncovered_support"])], "mlp")
    native = pd.read_csv(DATA / "graph_variance_weight_20261211/accuracy.csv")
    add(native[native.method.isin([*BASE, "npc_original"])], "mlp")
    local = pd.read_csv(DATA / "prototype_asymmetric_20261211/overview.csv")
    local = local[local.reference.eq("maxherding")]
    add(local, "candidate_accuracy", "max_local")
    add(local, "reference_accuracy", "maxherding")
    for bank in ORIGINAL:
        folder = DATA / "prototype_transfer_20261211" / bank
        for name in ("accuracy.csv", "asymmetric_readout.csv"):
            if (folder / name).exists():
                frame = pd.read_csv(folder / name)
                add(frame, "local", "npc_local")
                add(frame, "npc_original", "npc_original")
    npc = pd.read_csv(DATA / "npc_region_agreement_20261212/accuracy.csv")
    add(npc[npc.method.eq("agreement_npc")], "mlp")

    # Additional noise draws have their own actual MaxHerding fits at four budgets.
    fresh = pd.read_csv(DATA / "prototype_maxherding_20261211/confirmation/paired.csv")
    fresh = fresh[fresh.reference.isin([*BASE, "npc_original"]) & fresh["sample"].eq("official_test")]
    add(fresh.rename(columns={"reference":"method"}), "reference_accuracy")
    add(fresh, "candidate_accuracy", "max_local")
    transfer = pd.read_csv(DATA / "prototype_transfer_20261211/expanded/paired.csv")
    add(transfer[transfer.candidate.eq("npc_local")], "candidate_accuracy", "npc_local")
    portable = pd.read_csv(DATA / "prototype_asymmetric_20261211/fresh_simclr/paired.csv")
    portable = portable[portable.reference.isin(BASE)].assign(bank="fresh_simclr")
    add(portable.rename(columns={"reference":"method"}), "reference_accuracy")
    add(portable, "candidate_accuracy", "max_local")
    stl = pd.read_csv(DATA / "prototype_stl10_20261211/all_paired.csv").rename(columns={"noise_draw":"draw"})
    stl = stl[stl.reference.isin([m+"_native" for m in BASE])].assign(seed=0)
    stl["method"] = stl.reference.str.removesuffix("_native")
    add(stl, "reference_accuracy")
    add(stl, "candidate_accuracy", "max_local")

    all_rows = pd.concat(parts, ignore_index=True)
    assert all_rows.seed.eq(0).all() and all_rows.accuracy.between(0, 100).all()
    assert all_rows.annotation_sha256.str.fullmatch("[0-9a-f]{64}").all()
    assert all_rows.groupby(KEY[:-1]).annotation_sha256.nunique().max() == 1
    groups = all_rows.groupby(KEY + ["method"]).accuracy
    differences = groups.max() - groups.min()
    if differences.gt(1e-5).any():
        raise ValueError(f"Conflicting matched accuracies: {differences[differences.gt(1e-5)]}")
    wide = groups.first().unstack("method").dropna(subset=["maxherding"]).reset_index()
    replay = pd.read_csv(DATA / "npc_region_agreement_20261212/replay.csv").assign(draw=0)
    replay["npc_replay_differs"] = ~replay.matches_original_order | ~replay.matches_original_mask
    wide = wide.merge(replay[KEY + ["npc_replay_differs"]], how="left", on=KEY, validate="one_to_one")
    assert len(wide[wide.bank.isin(ORIGINAL) & wide.draw.eq(0) & wide.budget.le(1400)]) == 406
    return wide


if __name__ == "__main__":
    scores = collect()
    dest = HERE / "dec12_scores.csv"
    pending = dest.with_suffix(".pending")
    scores.to_csv(pending, index=False, float_format="%.6f")
    pending.replace(dest)
    print(scores.groupby("bank").count()[["maxherding", "max_local", "npc_local", "agreement_npc", "uncovered_support"]])
