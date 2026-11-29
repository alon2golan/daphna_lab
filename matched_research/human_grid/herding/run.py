"""CIFAR-100N replay of the original balanced and herding study workers."""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np


PROJECTS = Path("/cs/labs/daphna/tomn/projects")
BASE = PROJECTS / "cifar100n_expansion_20261129"
OUTPUT = BASE / "herding"
FAMILIES = {
    "balanced": "cifar100_balanced_compare_20261120",
    "fixed": "cifar100_balanced_depths_20261123",
    "reference": "cifar100_herding_20261119",
    "js": "cifar100_js_followup_20261120",
    "extension": "cifar100_js_broadcast_depths_20261129",
}
HUMAN = BASE / "inputs/human.npy"
CLEAN = BASE / "inputs/clean.npy"


def read(path):
    return json.loads(path.read_text())


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def write(path, data):
    path.write_text(json.dumps(data, indent=2) + "\n")


def verified_pool():
    meta = read(BASE / "inputs/manifest.json")
    if digest(HUMAN) != meta["human_sha256"] or digest(CLEAN) != meta["clean_sha256"]:
        raise ValueError("CIFAR-100N input changed")
    human, clean = np.load(HUMAN), np.load(CLEAN)
    if human.shape != (50000,) or int((human != clean).sum()) != 20100:
        raise ValueError("Unexpected CIFAR-100N label pool")
    return human, clean


def setup(family):
    verified_pool()
    source = PROJECTS / FAMILIES[family] / "study"
    root = OUTPUT / family
    root.mkdir(parents=True, exist_ok=False)
    p = read(source / "plan.json")
    info = dict(type="cifar100n", requested_rate=.402, realized_rate=.402, seed=None,
                source="CIFAR-100N noisy_label", mapping=None, train_count=50000, noisy_count=20100,
                path=str(HUMAN), sha256=digest(HUMAN), observed_path=str(HUMAN), observed_sha256=digest(HUMAN))
    p["human_manifest"] = str(BASE / "inputs/manifest.json")
    if family in ("balanced", "fixed"):
        p["cells"] = [dict(id=f"b{b}_cifar100n", budget=b, noise_type="cifar100n", noise_percent=40.2)
                      for b in sorted(set(c["budget"] for c in p["cells"]))]
        p["noises"] = {"cifar100n40.2": info}
        p["reused"] = {}
        if family == "fixed":
            p.update(reference=str(OUTPUT / "balanced"), reused_fits=0)
        else:
            (root / "cache").mkdir()
            (root / "cache/graphs").symlink_to(source / "cache/graphs")
    else:
        tasks = []
        for t in p["tasks"]:
            if t["condition"] == "clean":
                task = dict(t, id="cifar100n_"+t["method"], condition="cifar100n",
                            noise_type="cifar100n", noise_rate=.402)
                if task.get("reference_id"):
                    task["reference_id"] = task["reference_id"].replace("clean_", "cifar100n_", 1)
                tasks.append(task)
        p["tasks"] = tasks
        p["requested_evaluations"] = len(tasks) * len(p["budgets"])
        p["noises"] = {"cifar100n": info}
        p["reference_root"] = str(OUTPUT / "reference")
        # Copy common immutable files, isolate fits and caches from all older noisy pools.
        import shutil
        shutil.copytree(source / "inputs", root / "inputs", copy_function=shutil.copy2,
                        ignore=shutil.ignore_patterns("prior_fits.json"))
        write(root / "inputs/prior_fits.json", {})
        if "prior_fits.json" in p["input_sha256"]:
            p["input_sha256"]["prior_fits.json"] = digest(root / "inputs/prior_fits.json")
        write(root / "prior_fits.json", {})
    write(root / "plan.json", p)


def run(family, index):
    human, clean = verified_pool()
    root = OUTPUT / family
    p = read(root / "plan.json")
    if family in ("balanced", "fixed"):
        if family == "balanced":
            from deep_al.vast_noisy.balanced_compare20261120 import worker
            def human_noise(data, cfg, cache_dir, noise_type, noise_rate, noise_seed,
                            superclass_groups=None, noise_file=None):
                if noise_type != "cifar100n" or Path(noise_file) != HUMAN:
                    raise ValueError("Unexpected annotation source")
                np.testing.assert_array_equal(data.train_labels, clean)
                counts = np.bincount(clean*100 + human, minlength=10000).reshape(100, 100)
                return human.copy(), counts/counts.sum(1, keepdims=True), p["noises"]["cifar100n40.2"]
            worker.source._noise = human_noise
            # This archive-only clean subset is outside the trained A/D policies.
            # 40.2% yields fractional expected clean counts at most budgets.
            worker.source.clean_count = lambda n, rate: int(round(n * (1 - rate)))
        else:
            from deep_al.vast_noisy.balanced_depths20261123 import worker
        if worker.source.code_identity() != p["code"]:
            raise ValueError("Balanced worker revision differs from original")
        worker.run_cell(root, p, p["cells"][index])
    else:
        if family == "reference":
            from deep_al.vast_noisy.herding20261119 import worker
            ref = worker
        else:
            from deep_al.vast_noisy.herding_js_followup20261120 import worker
            ref = worker.reference
        ref.checked_plan(root)
        file = Path(read(root / "inputs/provenance.json")["files"]["train.labels"])
        np.testing.assert_array_equal(np.load(file), clean)
        tasks = [t for t in p["tasks"] if not t.get("reused")]
        worker.run(root, p, tasks[index])


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("family", choices=FAMILIES)
    parser.add_argument("index", type=int, nargs="?")
    args = parser.parse_args()
    if args.index is None:
        setup(args.family)
    else:
        run(args.family, args.index)
