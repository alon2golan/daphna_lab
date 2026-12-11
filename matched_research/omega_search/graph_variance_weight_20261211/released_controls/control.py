"""Run archived published U-Herding unchanged on missing original annotation vectors."""
import argparse
import csv
import hashlib
import json
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent
PROJECT = Path("/cs/labs/daphna/tomn/projects")
PAPER = PROJECT / "prototype_paper_controls_20261211"
METHOD = "released_uherding"
ASYM = ("asym20", "asym30", "asym40", "asym50")
PRIOR = ("clean", "sym20", "sym30", "sym40", "sym50", "cifar100n")
CASES = (*PRIOR[:-1], *ASYM, "cifar100n")
BUDGETS = tuple(range(100, 1401, 100))
HEAD = (100, 400, 800, 1400)
PINS = {"controls": "7b2b33b2c57361d8e997905e35cf7e47acfe8e095e86dfa31a16abf94744ebd3",
        "transfer": "92ee881a1aa1f05554a4666ca63fcf0e63b681bb392d6c1a38837b6adbd5dde7",
        "exploratory_nn": "94ebfe7b9e78424f58de68b3c52c03ebe6de2b2f401d80c4ea76050e0f3f322b"}


def digest(path):
    with Path(path).open("rb") as file:
        return hashlib.file_digest(file, "sha256").hexdigest()


def write_csv(path, rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    pending = path.with_suffix(".pending")
    with pending.open("w") as out:
        writer = csv.DictWriter(out, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    pending.replace(path)


def bindings():
    import controls
    import transfer
    import exploratory_nn
    import curve_readout
    assert digest(curve_readout.__file__) == "e247902f967a70d1f515a316cf8cf1876449b0eefee7646e79a1c1fcfa109576"
    for module in (controls, transfer, exploratory_nn):
        assert digest(module.__file__) == PINS[module.__name__]
    assert controls.P == PROJECT and controls.ROOT == PAPER
    controls.ROOT = ROOT
    transfer.CASES = CASES  # The archived full manifests already include all ten conditions.
    return controls, transfer, exploratory_nn


def validate_and_score(bank, cases, native, transfer, readout):
    _, _, view, eligible, hashes, observed, truth = transfer.archive(bank)
    x = np.load(view / "train_features.npy", mmap_mode="r")
    test = np.load(view / "test_features.npy", mmap_mode="r")
    baseline_audit = json.loads((PAPER / "release_order_audit.json").read_text())
    clean = PAPER / bank / "orders/clean/released_uherding.npz"
    with np.load(clean) as baseline:
        first = baseline["local"][:100].copy()
    for case in cases:
        fresh = case in ASYM
        source = ROOT if fresh else PAPER
        order = source / bank / "orders" / case / (METHOD + ".npz")
        order_hash = digest(order)
        with np.load(order) as record:
            local, rows, labels = (record[k] for k in ("local", "rows", "known"))
        assert len(local) == len(np.unique(local)) == 1400
        np.testing.assert_array_equal(rows, eligible[local])
        np.testing.assert_array_equal(labels, observed[case][local])
        np.testing.assert_array_equal(local[:100], first)
        history = []
        if fresh:
            for b in BUDGETS:
                p = ROOT / bank / "rounds" / case / f"{b:04d}/history.npz"
                history.append(digest(p))
                with np.load(p) as h:
                    np.testing.assert_array_equal(h["previous"], local[:b-100])
                    np.testing.assert_array_equal(h["q"], local[b-100:b])
                    np.testing.assert_array_equal(h["y"], labels[b-100:b])
                    assert np.isin(h["q"], h["can"]).all()
        else:
            prior = next(a for a in baseline_audit if a["bank"] == bank and a["condition"] == case)
            assert prior["order_sha256"] == order_hash and prior["annotation_sha256"] == hashes[case][1]
            history = prior["history_sha256"]
        head_path = source / bank / "output" / f"{case}_{METHOD}.csv"
        heads = {int(r["budget"]): r for r in csv.DictReader(head_path.open())}
        assert set(heads) == (set(HEAD) if fresh else set(BUDGETS))
        gallery = readout.neighbors(x, test, local)
        output = []
        for t, b in enumerate(BUDGETS):
            key = native.worker.study.membership_key(rows[:b], labels[:b])
            pred = observed[case][gallery[t]]
            head = heads.get(b)
            if head:
                assert (head["annotation_sha256"], head["membership_key"], int(head["seed"])) == (hashes[case][1], key, 0)
            output.append(dict(bank=bank, method=METHOD, condition=case, budget=b, seed=0,
                annotation_sha256=hashes[case][1], membership_key=key, one_nn=100*np.mean(pred==truth),
                mlp=float(head["mlp"]) if head else "", test_count=len(truth), order_sha256=order_hash,
                source="original paired asymmetric draw" if fresh else "reused original released trajectory",
                one_nn_correct=int(np.count_nonzero(pred==truth)), native_provenance=head["provenance"] if head else ""))
        write_csv(ROOT / "exports" / bank / (case + ".csv"), output)
        audit = dict(bank=bank, condition=case, eligible_count=len(eligible), feature_sha256=digest(view/"train_features.npy"),
                     test_labels_sha256=digest(view/"test_targets.npy"), order_sha256=order_hash, annotation_sha256=hashes[case][1],
                     first100_equals_released_clean=True, history_sha256=history, inputs_match_entire_frozen_bank=True)
        (ROOT / "exports" / bank / (case + ".json")).write_text(json.dumps(audit, indent=2)+"\n")


def run(mode, bank, index):
    native, transfer, readout = bindings()
    if mode == "check":
        source = native.P/"cifar100_published_uherding_byol_20261203"
        assert digest(source/"run.py")=="11f6de6a2dedafee88fbfac0bac25e1cf399063d1971b59f2d4a3bb9e5337275"
        assert digest(source/"authors/uherding.py")=="ea6bdb585893bea7f88b79a87af8a8a066145a82156cb8a6fa62dec1bdb03d0c"
        assert callable(readout.neighbors)
        print("Released selector, transfer, nearest-neighbor imports and hashes verified", flush=True)
        return
    if mode == "reused":
        validate_and_score(bank, PRIOR[:-1] if bank == "imagenet50" else PRIOR, native, transfer, readout)
        return
    case = ASYM[index]
    if mode == "acquire":
        native.released(bank, case)
    elif mode == "fit":
        native.BUDGETS = list(HEAD)
        native.fit(bank, case, METHOD)
        validate_and_score(bank, [case], native, transfer, readout)


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode",choices=("acquire","fit","reused","check"))
    parser.add_argument("bank",choices=("simclr","imagenet50"))
    parser.add_argument("index",type=int,nargs="?",default=0,choices=range(4))
    a=parser.parse_args()
    run(a.mode,a.bank,a.index)
