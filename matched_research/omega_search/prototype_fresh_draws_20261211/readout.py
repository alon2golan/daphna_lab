"""Score independent NPC trajectories with already-frozen inductive prototype maps."""
import argparse
import csv
import sys

import numpy as np

import run as study

FROZEN = study.P / "prototype_transfer_20261211"
sys.path.insert(0, str(FROZEN))
import transfer


def score(bank, draw, partial=False):
    work = study.ROOT / str(draw) / bank
    inputs = work / "inputs"
    meta = study.read(inputs / "inputs.json")
    eligible = np.load(inputs / "global_rows.npy")
    assert study.sha(inputs / "global_rows.npy") == meta["eligible_sha256"]
    raw = np.load(inputs / "train_features.npy", mmap_mode="r")
    test = np.load(inputs / "test_features.npy", mmap_mode="r")
    truth = np.load(inputs / "test_targets.npy")
    assert np.array_equal(np.bincount(truth), np.full(100, 100))
    geometry = FROZEN / "confirmation" / bank / "geometry"
    cache = study.read(geometry / "manifest.json")
    audit = study.read(FROZEN / bank / "audit.json")
    assert cache["bank"] == bank and cache["neighbor_hash"] == audit["raw_neighbor_order_sha256"]
    for name, filename in [("features", "train_features"), ("test_features", "test_features"), ("test_targets", "test_targets")]:
        assert audit[name] == study.sha(inputs / (filename + ".npy"))
    maps = {}
    for mode in ("local", "global"):
        files = [geometry / f"{mode}_{part}.npy" for part in ("train", "test")]
        for f in files:
            assert study.sha(f) == cache["files"][f.name]
        maps[mode] = tuple(np.load(f, mmap_mode="r") for f in files)
    frozen = transfer.original(False)
    mean = raw.mean(axis=0)
    maps["simple"] = (frozen["unit"](raw - mean), frozen["unit"](test - mean))
    scores = []
    for case in study.RATES:
        vector = meta["annotations"][case]
        assert study.sha(vector["full"]) == vector["full_sha256"]
        known = np.load(vector["full"])[eligible]
        np.testing.assert_array_equal(known, np.load(inputs / f"{case}.npy"))
        for arm in study.ARMS:
            directory = work / "runs" / case / arm
            if not (directory / "summary.json").is_file():
                if partial:
                    continue
                raise RuntimeError(f"Awaiting complete trajectory for {draw} {bank} {case} {arm}")
            cli = study.read(directory / "actual_cli.json")
            assert cli[cli.index("--al") + 1] == arm and cli[cli.index("--max_epoch") + 1] == "500"
            previous = np.empty(0, dtype=int)
            for budget in study.BUDGETS:
                f = directory / "fits" / f"{budget:05d}"
                released = study.read(f / "paired_metrics.json")
                record = study.read(f / "baseline_result.json")
                assert study.sha(f / "fit_inputs.npz") == record["fit_inputs_sha256"]
                assert released["annotation_sha256"] == vector["full_sha256"] and released["seed"] == 0
                with np.load(f / "fit_inputs.npz") as fit:
                    ix, labels, keep = fit["acquired_indices"], fit["observed_labels"], fit["base_keep"]
                np.testing.assert_array_equal(ix[:-100], previous)
                previous = ix.copy()
                assert ix.shape == (budget,) and len(np.unique(ix)) == budget
                assert ix.min() >= 0 and ix.max() < len(eligible)
                assert keep.dtype == bool and int(keep.sum()) == released["kept"] and keep.any()
                np.testing.assert_array_equal(labels, known[ix])
                with np.load(f / "global_history.npz") as history:
                    np.testing.assert_array_equal(history["global_rows"], eligible[ix])
                    np.testing.assert_array_equal(history["kept"], keep)
                if budget == 100:
                    first = study.archive(bank) / "runs" / case / arm / "fits/00100/fit_inputs.npz"
                    with np.load(first) as original:
                        np.testing.assert_array_equal(original["acquired_indices"], ix)
                row = dict(bank=bank, draw=draw, seed=0, condition=case, acquisition=arm, budget=budget,
                           annotation_sha256=vector["full_sha256"], retained=int(keep.sum()),
                           npc_linear=released["released_linear"], retained_1nn=released["one_nn_kept"])
                for name, (train, assessment) in maps.items():
                    prediction = frozen["predict"](train, assessment, ix[keep], labels[keep], euclidean=name == "simple")
                    row[name] = round(100 * np.mean(prediction == truth), 6)
                scores.append(row)
    if not scores and partial:
        return
    assert len(scores) == 112 or (partial and len(scores) % 14 == 0)
    target = work / ("partial_accuracy.csv" if partial else "accuracy.csv")
    temp = target.with_suffix(".pending")
    with temp.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(scores[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(scores)
    temp.replace(target)
    print(bank, draw, "verified", len(scores), "fresh acquisition checkpoints")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("bank", choices=study.BANKS)
    parser.add_argument("draw", type=int, choices=study.DRAWS)
    parser.add_argument("--partial", action="store_true")
    args = parser.parse_args()
    score(args.bank, args.draw, args.partial)
