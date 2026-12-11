"""Publish only scores whose labels, source order, first batch and released readouts agree."""
import csv
import hashlib
import json
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent
REF = ROOT.parent / "cifar100_published_controls_45k_20261129"
CASES = ["clean", "sym20", "sym30", "sym40", "sym50", "cifar100n"]
METHODS = ["two_masks", "npc", "weighted_npc", "probcover"]
HEADS = ["released_linear", "one_nn_all", "one_nn_kept"]


def write(name, rows):
    if rows:
        target = ROOT / (name + ".csv")
        pending = target.with_suffix(".pending")
        with pending.open("w", newline="") as handle:
            out = csv.DictWriter(handle, fieldnames=list(rows[0]), lineterminator="\n")
            out.writeheader()
            out.writerows(rows)
        pending.replace(target)


def read(path):
    return json.loads(path.read_text())


def collect():
    inputs = REF / "inputs"
    meta = read(inputs/"inputs.json")
    eligible = np.load(inputs/"global_rows.npy")
    scores, pairs = [], []
    for cond in CASES:
        annotation = meta["annotations"][cond]
        labels = np.load(annotation["full"])
        assert hashlib.sha256(Path(annotation["full"]).read_bytes()).hexdigest() == annotation["full_sha256"]
        mask_path = ROOT / ("masks_"+cond+".json")
        if not mask_path.exists():
            continue
        audit = read(mask_path)
        if len(audit) < 2:
            continue
        assert audit[1]["equal_mask_second_batch_exact"] and audit[1]["previous_budget"] == 100
        previous = {m: np.empty(0, dtype=int) for m in METHODS}
        for budget in range(100,1401,100):
            candidate = ROOT/"runs"/cond/"npc/fits"/f"{budget:05d}"/"paired_metrics.json"
            if not candidate.is_file():
                break
            first = {}
            metric = {}
            for method in METHODS:
                folder = candidate.parent if method == "two_masks" else REF/"runs"/cond/method/"fits"/f"{budget:05d}"
                m = read(folder/"paired_metrics.json")
                assert (m["condition"],m["budget"],m["seed"],m["annotation_sha256"],m["eligible_sha256"],
                        m["test_count"]) == (cond,budget,0,annotation["full_sha256"],meta["eligible_sha256"],10000)
                with np.load(folder/"global_history.npz") as h:
                    rows, observed, keep = h["global_rows"],h["observed_labels"],h["kept"]
                    np.testing.assert_array_equal(rows[:len(previous[method])], previous[method])
                    np.testing.assert_array_equal(observed, labels[rows])
                    assert len(np.unique(rows)) == len(rows) == budget and np.isin(rows,eligible).all()
                    assert keep.dtype == bool and int(keep.sum()) == m["kept"]
                    if budget == 100:
                        first[method] = (rows.copy(), observed.copy(), keep.copy())
                    previous[method] = rows.copy()
                metric[method] = m
                scores.append(dict(condition=cond,budget=budget,seed=0,method=method,annotation_sha256=annotation["full_sha256"],
                                   kept=m["kept"],**{head:m[head] for head in HEADS}))
            if budget == 100:
                for a,b in zip(first["two_masks"],first["npc"]):
                    np.testing.assert_array_equal(a,b)
                for head in HEADS:
                    np.testing.assert_allclose(metric["two_masks"][head],metric["npc"][head],atol=1e-6,rtol=0)
            for head in HEADS:
                best = max(METHODS[1:], key=lambda m:metric[m][head])
                for ref in [*METHODS[1:],"strongest"]:
                    actual = best if ref == "strongest" else ref
                    pairs.append(dict(condition=cond,budget=budget,head=head,reference=ref,actual_reference=actual,
                                      accuracy=metric["two_masks"][head],reference_accuracy=metric[actual][head],
                                      delta_pp=round(metric["two_masks"][head]-metric[actual][head],6)))
    write("accuracy",scores)
    write("paired",pairs)
    grouped = {}
    for row in pairs:
        key = (row["condition"],row["head"],row["reference"])
        grouped.setdefault(key,[]).append(row["delta_pp"])
    stats = []
    for (cond,head,ref),gaps in grouped.items():
        wins = sum(g>0 for g in gaps)
        mean = sum(gaps)/len(gaps)
        stats.append(dict(condition=cond, head=head, reference=ref, budgets=len(gaps), wins=wins,
                          ties=sum(g==0 for g in gaps), mean_pp=mean,
                          passed=(wins>=12 and round(mean,6)>=.5) if len(gaps)==14 else ""))
    write("summary",stats)
    print(f"Verified {len(scores)} method checkpoints and {len(pairs)} paired readouts")


if __name__ == "__main__":
    collect()
