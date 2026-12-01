"""Fill only missing seed-0 NPC candidate and published-control trajectories."""
import argparse
import fcntl
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import sys

import numpy as np

PROJECTS = Path("/cs/labs/daphna/tomn/projects")
PUBLISHED = PROJECTS / "cifar100_published_controls_45k_20261129"
CANDIDATES = PROJECTS / "cifar100_npc_bootstrap_weight_45k_20261129"
SHARED = PROJECTS / "cifar100_grid_fill_20261201"
REFERENCE_CODE = "d247450bda885e06bdf69096110292878fea0085d49ce3aaf8ce362869a9c40e"
CANDIDATE_CODE = "fe1e6dad2e3c5313825021f87419e931543066a7ea3c65ff899c507196a19004"
EXISTING = ("clean", "sym20", "asym20", "asym30")
NEW = ("sym40", "asym40")
MODIFIED = ("additive", "risk_only")
TASKS = [(c,a) for c in EXISTING for a in MODIFIED] + [
    (c,a) for c in NEW for a in ("npc","weighted_npc","probcover",*MODIFIED)
]


def load(root, name, expected):
    file = root / "code/run.py"
    if hashlib.sha256(file.read_bytes()).hexdigest() != expected:
        raise ValueError(f"Frozen runner changed: {file}")
    sys.path.insert(0, str(file.parent))
    spec = importlib.util.spec_from_file_location(name, file)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def append_inputs(ref):
    folder = PUBLISHED / "inputs"
    manifest = folder / "inputs.json"
    with (folder / "grid_fill.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        meta = ref.check_inputs()
        clean = np.load(ref.OFFICIAL / "inputs/train_targets.npy")
        np.testing.assert_array_equal(clean, np.load(ref.HUMAN / "clean.npy"))
        ref.verify(ref.HUMAN / "human.npy", ref.HUMAN_SHA)
        ids = np.load(folder / "global_rows.npy")
        np.testing.assert_array_equal(np.load(folder / "train_targets.npy"), clean[ids])
        np.testing.assert_array_equal(np.load(folder / "cifar100n.npy"), np.load(ref.HUMAN / "human.npy")[ids])
        shared = json.loads((SHARED / "plan.json").read_text())
        if shared["seed"] != 0:
            raise ValueError("Wrong shared acquisition seed")
        initial = json.dumps(meta, sort_keys=True)
        for c in NEW:
            source = SHARED / f"{c}_observed.npy"
            pinned = shared["noises"][c]
            if Path(pinned["observed_path"]) != source:
                raise ValueError(f"Wrong annotation source for {c}")
            ref.verify(source, pinned["observed_sha256"])
            labels = np.load(source)
            if (labels.shape != (50000,) or not np.all((labels >= 0) & (labels < 100))
                    or pinned["requested_rate"] != 0.4
                    or not np.isclose(np.mean(labels != clean), pinned["realized_rate"], rtol=0, atol=1e-12)):
                raise ValueError(f"Invalid original-bank 40% vector: {source}")
            subset = folder / f"{c}.npy"
            if subset.exists():
                np.testing.assert_array_equal(np.load(subset), labels[ids])
            else:
                tmp = folder / f"{c}.pending.npy"
                np.save(tmp, labels[ids])
                os.replace(tmp, subset)
            record = dict(full=str(source), full_sha256=ref.npc.file_sha256(source),
                          subset_sha256=ref.npc.file_sha256(subset))
            if c in meta["annotations"] and meta["annotations"][c] != record:
                raise ValueError(f"Existing vector differs: {c}")
            meta["annotations"][c] = record
        if json.dumps(meta, sort_keys=True) != initial:
            tmp = manifest.with_suffix(".pending.json")
            tmp.write_text(json.dumps(meta, indent=2)+"\n")
            os.replace(tmp, manifest)
        print({c:meta["annotations"][c] for c in NEW}, flush=True)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("task", choices=["prepare", *map(str, range(len(TASKS)))])
    args = p.parse_args()
    ref = load(PUBLISHED, "frozen_published", REFERENCE_CODE)
    ref.verify(Path(ref.npc.__file__), ref.WRAPPER_SHA)
    if args.task == "prepare":
        append_inputs(ref)
        return
    c, arm = TASKS[int(args.task)]
    print(c, arm, flush=True)
    if arm in MODIFIED:
        candidate = load(CANDIDATES, "frozen_candidate", CANDIDATE_CODE)
        candidate.TASKS = [(c, arm)]
        candidate.run(0)
    else:
        ref.TASKS = [(c, arm)]
        ref.run(0)


if __name__ == "__main__":
    main()
