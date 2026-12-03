"""Check selection histories and run the unchanged five-budget native evaluation."""
import argparse
import csv
from pathlib import Path

import numpy as np

import design as d
import hard_audit
import run_confirm as paired


worker = paired.NATIVE


def setup(method):
    paired.ROOT = hard_audit.ROOT = d.ROOT / "heads" / method
    paired.ORIGINAL = d.ORIGINAL
    paired.METHOD = hard_audit.METHOD = method
    paired.TASKS = hard_audit.TASKS = [("five", h, c) for h in d.HEADS for c in d.CASES]


def link(target, original):
    if not target.exists():
        target.symlink_to(original, target_is_directory=True)
    if target.resolve() != original.resolve():
        raise ValueError(f"Unexpected input link {target}")


def prepare():
    original = worker.checked_plan(d.ORIGINAL)
    provenance = worker.source.read(d.ORIGINAL / "inputs/provenance.json")
    for key in ("train.labels", "test.labels"):
        if worker.a.manifests.file_hash(provenance["files"][key]) != provenance["sha256"][key]:
            raise ValueError(f"Changed bank vector {key}")
    np.testing.assert_array_equal(np.load(provenance["files"]["train.labels"]), np.load(d.HUMAN / "clean.npy"))
    if worker.a.manifests.file_hash(d.HUMAN / "human.npy") != d.HUMAN_SHA:
        raise ValueError("Wrong official human fine labels")
    if not (d.ORIGINAL / "anchor_check.json").exists():
        raise ValueError("Canonical author acquisitions have not passed their geometry audit")
    with (d.ROOT / "anchor_jobs.csv").open() as handle:
        allocations = {r["method"]: r for r in csv.DictReader(handle)}
    for method in d.METHODS:
        setup(method)
        paired.prepare()
        for head in d.HEADS:
            held = worker.checked_plan(d.INPUTS / str(head))
            root = d.acquisition(method, head)
            root.mkdir(parents=True, exist_ok=True)
            link(root / "inputs", d.ORIGINAL / "inputs")
            np.testing.assert_array_equal(np.load(root / "inputs/eligible.npy"), np.load(d.INPUTS / str(head) / "inputs/eligible.npy"))
            acq_plan = dict(original, methods=[method], tasks=[])
            acq_plan["noises"] = dict(held["noises"])
            if held["noises"]["cifar100n"]["observed_sha256"] != d.HUMAN_SHA:
                raise ValueError("Unaligned human vector in held-out fold")
            for case in d.CASES:
                noise = held["noises"][case]
                if (noise["draw"], noise["observed_sha256"], worker.a.manifests.file_hash(noise["observed_path"])) != (
                    d.DRAWS[head], d.HASHES[head, case], d.HASHES[head, case]):
                    raise ValueError("Unmatched held-out noise")
                if noise["observed_sha256"] == original["noises"][case]["observed_sha256"]:
                    raise ValueError("The new synthetic draw repeats the original")
                acq_plan["tasks"].append(dict(id=f"{case}_{method}", method=method, condition=case,
                                              noise_type=noise["type"], noise_rate=noise["requested_rate"]))
            if (acq_plan["seed"], acq_plan["epochs"], acq_plan["budgets"]) != (0, 300, list(range(100, 2001, 100))):
                raise ValueError("Unexpected acquisition-head or purchase schedule")
            worker.write(root / "plan.json", acq_plan)
            if method != d.MARGIN:
                orders = root / "orders"
                orders.mkdir(exist_ok=True)
                anchor = d.ORIGINAL / "orders" / f"clean_{method}"
                summary = worker.source.read(anchor / "complete.json")
                allocation = allocations[method]
                if not summary["actual_release_greedy"] or (allocation["state"], allocation["allocated_gpu"]) != ("COMPLETED", "gres/gpu:a5000=1"):
                    raise ValueError("Canonical weight needs actual same-device greedy history")
                fresh = d.PROJECT / "cifar100_released_weights_fresh_20261203" / method / "primary/20261231/orders" / f"asym40_{method}"
                if not worker.source.read(fresh / "complete.json")["actual_release_greedy"]:
                    raise ValueError("The independent anchor did not rerun the greedy selector")
                for budget in range(100, 2001, 100):
                    rel = Path(f"query_{budget:04d}/history.npz")
                    with np.load(anchor / rel) as first, np.load(fresh / rel) as second:
                        for field in ("previous", "candidate", "picked", "weight_sha"):
                            np.testing.assert_array_equal(first[field], second[field])
                        np.testing.assert_allclose(first["bandwidth"], second["bandwidth"], rtol=2e-6, atol=1e-7)
                link(orders / anchor.name, anchor)


def ordered(kind, head, case, eligible):
    method = paired.METHOD
    root = d.acquisition(method, head)
    noise = worker.checked_plan(root)["noises"][case]
    head_plan = worker.checked_plan(paired.roots(kind, head)[1])
    if head_plan["noises"][case]["observed_sha256"] != d.HASHES[head, case] or noise["observed_sha256"] != d.HASHES[head, case]:
        raise ValueError("Acquisition and evaluation use different annotations")
    np.testing.assert_array_equal(eligible, np.load(root / "inputs/eligible.npy"))
    oracle = worker.AcquiredOracle(noise["observed_path"], eligible, noise["observed_sha256"])
    folder = d.history(method, head, case)
    summary = worker.source.read(folder / "complete.json")
    if (summary["rows"] != 2000 or summary["actual_release_greedy"] != (method == d.MARGIN)
            or "a5000" not in summary["device"].lower()):
        raise ValueError("Unexpected acquisition certificate")
    local = np.empty(0, dtype=np.int64)
    remaining = np.arange(len(eligible))
    rng = np.random.RandomState(0)
    for budget in range(100, 2001, 100):
        rel = Path(f"query_{budget:04d}/history.npz")
        with np.load(folder / rel) as step:
            size = len(step["candidate"])
            np.testing.assert_array_equal(step["candidate"], rng.permutation(remaining)[:size])
            np.testing.assert_array_equal(step["previous"], local)
            picked = step["picked"]
            if len(np.unique(picked)) != 100 or not np.isin(picked, step["candidate"]).all():
                raise ValueError("Invalid purchased batch")
            np.testing.assert_array_equal(step["answers"], oracle.query(eligible[picked]))
            if method != d.MARGIN:
                with np.load(d.ORIGINAL / "orders" / f"clean_{method}" / rel) as anchor:
                    for name in ("candidate", "previous", "picked", "bandwidth", "weight_sha"):
                        np.testing.assert_array_equal(step[name], anchor[name])
            if budget == 100:
                with np.load(d.PAPER / "released_first_batch.npz") as warm:
                    np.testing.assert_array_equal(picked, warm["picked"])
                    np.testing.assert_array_equal(step["candidate"], warm["candidate"])
        local = np.r_[local, picked]
        remaining = np.setdiff1d(remaining, picked)
    if len(np.unique(local)) != 2000:
        raise ValueError("Repeated purchase")
    return eligible[local]


def collect(partial=False):
    for only_nn, filename in ((False, "accuracy.csv"), (True, "one_nn.csv")):
        records = []
        for method in d.METHODS:
            setup(method)
            hard_audit.collect(only_nn, ordered)
            output = paired.ROOT / filename
            if partial and not output.exists():
                continue
            with output.open() as handle:
                part = list(csv.DictReader(handle))
            if not partial and len(part) != len(d.HEADS) * len(d.CASES) * len(d.FIVE):
                raise ValueError(f"Missing evaluated trajectories for {method}")
            records.extend(part)
        if not records:
            continue
        target = d.ROOT / ("new_" + filename)
        tmp = target.with_suffix(".tmp")
        with tmp.open("w", newline="") as handle:
            writer = csv.DictWriter(handle, fieldnames=list(records[0]), lineterminator="\n")
            writer.writeheader()
            writer.writerows(records)
        tmp.replace(target)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("prepare", "fit", "collect"))
    parser.add_argument("index", type=int, nargs="?")
    parser.add_argument("--partial", action="store_true")
    args = parser.parse_args()
    if args.action == "prepare":
        prepare()
    elif args.action == "collect":
        collect(args.partial)
    else:
        method, head, case = d.TASKS[args.index]
        setup(method)
        index = paired.TASKS.index(("five", head, case))
        paired.purchased_rows = lambda eligible: ordered("five", head, case, eligible)
        paired.fit(index, only_nn=True)
        paired.fit(index)
