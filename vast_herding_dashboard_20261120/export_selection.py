"""Export the exact paired acquisition histories, with no changes to the evaluation MLP."""
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd


HERE = Path(__file__).resolve().parent
DATA = HERE.parent / "matched_research/omega_search"
KEY = ["bank", "condition", "budget", "seed", "annotation_sha256"]
PARENTS = ["probcover", "maxherding", "uherding"]
STUDY = DATA / "shared_replacements_20261212/original"


def get_overlap(folder, method, ref):
    audit = json.loads((folder/"order_audit.json").read_text())
    def read(arm):
        record = audit["arms"][arm]
        assert record["unit_replay"] == 1400
        with np.load(folder/"orders"/f"{arm}.npz") as f:
            rows = f["rows"].astype("<i8")
        assert len(rows) == len(set(rows)) == 1400
        assert hashlib.sha256(rows.tobytes()).hexdigest() == record["order_sha256"]
        return rows
    parent, trial = read("unit"), read(method)
    np.testing.assert_array_equal(parent[:100], trial[:100])
    records = []
    for b in range(100,1401,100):
        shared = len(set(parent[:b]).intersection(trial[:b]))
        records.append(dict(bank=folder.name, budget=b, parent=ref, candidate=method,
                            same_images=shared, changed_images=b-shared))
    return records


def export():
    data = pd.read_csv(STUDY/"accuracy.csv")
    cases = data.pivot(index=KEY, columns="method", values="mlp").dropna(subset=["shared_pc"])
    controls = pd.read_csv(DATA/"graph_variance_weight_20261211/accuracy.csv")
    refs = controls[controls.method.isin(PARENTS)].pivot(index=KEY, columns="method", values="mlp")
    out = cases.join(refs[PARENTS]).reset_index()
    assert out[PARENTS].notna().all().all() and out.seed.eq(0).all()
    assert not out.duplicated(["bank", "condition", "budget"]).any()
    assert out[out.condition.eq("clean")].groupby("bank").size().to_dict() == dict(byol=14, simclr=14, imagenet50=14)
    pairs = pd.read_csv(STUDY/"paired.csv").query("metric == 'mlp' and candidate == 'shared_pc'")
    expected = pairs[pairs.reference.eq("best_three")].set_index(KEY).sort_index()
    scores = out.set_index(KEY).sort_index()
    assert expected.index.equals(scores.index)
    np.testing.assert_allclose(scores.shared_pc, expected.candidate_accuracy)
    np.testing.assert_allclose(scores.shared_pc - scores[PARENTS].max(axis=1), expected.delta_pp, atol=1e-6)
    changes = pd.DataFrame([row for bank in out.bank.unique() for row in
                            get_overlap(STUDY/bank, "shared_pc", "probcover")])
    out = out.merge(changes, on=["bank","budget"], validate="many_to_one", how="left")
    assert out.changed_images.notna().all()
    assert (out.query("budget == 100").changed_images == 0).all()
    assert (out.query("budget > 100").changed_images > 0).all()
    return out.sort_values(["bank","condition","budget"])


if __name__ == "__main__":
    scores = export()
    scores.to_csv(HERE/"dec12_selection.csv", index=False, float_format="%.6f")
    print(len(scores), "matched native measurements")
