"""Report each NPC run against its instrumented unit arm and genuine original classifiers."""
from pathlib import Path
import sys

import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
from paired_acquisition_scores import KEY, compare, summarize, write


def report():
    files = sorted(HERE.glob("*/*/scores/*.csv"))
    if not files:
        return
    rows = pd.concat([pd.read_csv(p) for p in files], ignore_index=True)
    assert set(rows.method) <= {"unit", "agreement"} and rows.seed.eq(0).all()
    for (bank, arm, case), group in rows.groupby(["bank", "method", "condition"]):
        assert sorted(group.budget) == list(range(100, 1401, 100))
        assert group.test_count.eq(2500 if bank == "imagenet50" else 10000).all()
        assert group.kept.between(1, group.budget).all()
        assert group.fit_sha256.str.fullmatch(r"[a-f0-9]{64}").all()
        assert group.mlp.between(0, 100).all() and group.one_nn.between(0, 100).all()
    rows["method"] = rows.method.map(dict(unit="paired_npc", agreement="agreement_npc"))
    archive = pd.read_csv(HERE.parent / "graph_variance_weight_20261211/accuracy.csv")
    original = archive[archive.method.eq("npc_original")]
    unit = rows[rows.method.eq("paired_npc")].merge(original[KEY + ["mlp","one_nn"]], on=KEY,
              suffixes=("", "_archived"), validate="one_to_one")
    assert len(unit) == rows.method.eq("paired_npc").sum()
    unit["native_gap_pp"] = (unit.mlp - unit.mlp_archived).round(6)
    unit["nearest_gap_pp"] = (unit.one_nn - unit.one_nn_archived).round(6)
    write(unit, HERE / "replay.csv")
    write(rows, HERE / "accuracy.csv")
    paired = compare(rows, archive, ["agreement_npc"], {"agreement_npc": ["paired_npc"]})
    if len(paired):
        write(paired, HERE / "paired.csv")
        write(summarize(paired), HERE / "summary.csv")
    print(f"{len(rows)} native checkpoints, {len(unit)} original-NPC replay checkpoints, {len(paired)} paired contrasts")


if __name__ == "__main__":
    report()
