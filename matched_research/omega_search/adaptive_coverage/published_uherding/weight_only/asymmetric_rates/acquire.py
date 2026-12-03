"""Acquire the released margin on actual purchased answers, or certify the frozen geometry."""
import argparse
import hashlib
from pathlib import Path

import numpy as np
import torch

import design as d
import study as change
from snapshot_io import use_copied_inputs

release = change.release
worker = change.worker


def genuine_margin(case):
    root = change.ROOT
    plan, arrays, eligible, cfg = change.load()
    if cfg.RNG_SEED != 0:
        raise ValueError("Margin acquisition head must retain the released seed zero")
    features = np.asarray(arrays["train.features"][eligible])
    unit = worker.a.unit_features(features)
    data = torch.utils.data.TensorDataset(torch.from_numpy(unit), torch.zeros(len(eligible), dtype=torch.long))
    cls, count = release.released_selector(features)
    rng = np.random.RandomState(0)
    oracle = change.get_oracle(plan, case, eligible)
    folder = root / "orders" / f"{case}_{d.MARGIN}"
    local = np.empty(0, dtype=np.int64)
    labels = local.copy()
    remaining = np.arange(len(eligible))

    for budget in plan["budgets"]:
        query = folder / f"query_{budget:04d}"
        query.mkdir(parents=True, exist_ok=True)
        record = query / "history.npz"
        if record.exists() or budget == 100:
            h = change.archive(record if record.exists() else d.PAPER / "released_first_batch.npz")
            candidates = rng.permutation(remaining)[:count(len(local), 100, 35000)]
            np.testing.assert_array_equal(candidates, h["candidate"])
            if record.exists():
                np.testing.assert_array_equal(h["previous"], local)
            picked = h["picked"]
            bandwidth = float(h.get("bandwidth", 1.0))
            temperature = float(h.get("temperature", 1.0))
        else:
            picked, candidates, bandwidth, temperature = release.choose(
                cls, count, rng, features, unit, data, cfg, local, labels, remaining, query)
        if len(np.unique(picked)) != 100 or not np.isin(picked, candidates).all() or np.isin(picked, local).any():
            raise ValueError("Invalid published margin batch")
        answers = oracle.query(eligible[picked])
        if record.exists():
            np.testing.assert_array_equal(answers, h["answers"])
        else:
            worker.study.save_npz(record, previous=local, picked=picked, candidate=candidates,
                                  bandwidth=bandwidth, temperature=temperature, answers=answers)
        local, labels = np.r_[local, picked], np.r_[labels, answers]
        remaining = np.setdiff1d(remaining, picked)
        torch.cuda.empty_cache()
        print(case, budget, "released margin", flush=True)
    worker.write(folder / "complete.json", dict(method=d.MARGIN, condition=case, rows=len(local),
                 actual_release_greedy=True, device=torch.cuda.get_device_name(), source=release.PINNED["uherding.py"]))


def run(index):
    method, head, case = d.TASKS[index]
    for path, digest in [(Path(change.__file__), "06f473c5c38825526e3a9ece7f651cd6b327e0abf392c670f18abeba9618446b"),
                         (Path(change.__file__).parent / "intervention.py", "ec1a62880f1ca91c283f4de86d8473c5a9e0f1fa98842c51c8d415f94f3b4b47"),
                         (Path(release.__file__), change.ADAPTER_SHA)]:
        if hashlib.sha256(path.read_bytes()).hexdigest() != digest:
            raise ValueError(f"Changed released-code adapter {path}")
    release.verified_source()
    if "a5000" not in torch.cuda.get_device_name().lower():
        raise ValueError("Released geometry needs the same A5000 device")
    change.ROOT = d.acquisition(method, head)
    plan, _, _, cfg = change.load()
    if (cfg.RNG_SEED, plan["noises"][case]["observed_sha256"]) != (0, d.HASHES[head, case]):
        raise ValueError("Unmatched acquisition seed or observation vector")
    use_copied_inputs(worker.evaluate.inputs)
    with worker.lock(change.ROOT / "locks" / f"{case}.lock"):
        if method == d.MARGIN:
            genuine_margin(case)
        else:
            if (method, case) in change.ANCHORS:
                raise ValueError("Expected a checked geometry-only replay")
            change.acquire(method, case)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("index", type=int, choices=range(len(d.TASKS)))
    run(parser.parse_args().index)
