"""Replay the published acquisition independently for every new annotation vector."""
import argparse
import hashlib
import importlib.util
import json
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np

ROOT = Path(__file__).resolve().parent
P = Path("/cs/labs/daphna/tomn/projects")
ORIG = P / "cifar100_published_controls_45k_20261129"
SPLIT = P / "cifar100_covsplit_20261208"
HUMAN = P / "cifar100n_expansion_20261129/inputs"
DRAWS = (2026121201, 2026121202)
BANKS = ("byol", "simclr")
RATES = ("sym20", "sym30", "sym40", "sym50")
ARMS = ("npc", "weighted_npc")
BUDGETS = tuple(range(100, 1401, 100))
TASKS = [(d, b, r, a) for d in DRAWS for r in RATES for b in BANKS for a in ARMS]


def sha(path):
    with Path(path).open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def read(path):
    return json.loads(Path(path).read_text())


def archive(bank):
    return ORIG if bank == "byol" else SPLIT / bank / "npc_reference"


def save_array(path, value):
    if path.is_file():
        np.testing.assert_array_equal(np.load(path), value)
        return
    temp = path.with_suffix(".pending.npy")
    np.save(temp, value)
    temp.replace(path)


def prepare():
    from deep_al.vast_noisy.noise import generate_noise

    for draw in DRAWS:
        for bank in BANKS:
            reference = archive(bank) / "inputs"
            meta = read(reference / "inputs.json")
            bank_files = read(SPLIT / bank / "inputs/provenance.json")["files"]
            clean = np.load(bank_files["train.labels"])
            np.testing.assert_array_equal(clean, np.load(HUMAN / "clean.npy"))
            assert sha(HUMAN / "human.npy") == "fbe91e5598e2311cdd78a17f0123c76b4000446c044027f5584f096597fe5319"
            np.testing.assert_array_equal(np.load(bank_files["test.labels"]), np.load(reference / "test_targets.npy"))
            ids = np.load(reference / "global_rows.npy")
            assert sha(reference / "global_rows.npy") == meta["eligible_sha256"]
            np.testing.assert_array_equal(clean[ids], np.load(reference / "train_targets.npy"))
            np.testing.assert_array_equal(np.load(HUMAN / "human.npy")[ids], np.load(reference / "cifar100n.npy"))
            work = ROOT / str(draw) / bank
            inputs = work / "inputs"
            inputs.mkdir(parents=True, exist_ok=True)
            for name in ["global_rows.npy", "superclasses.json", "train_features.npy", "test_features.npy",
                         "train_targets.npy", "test_targets.npy", "clean.npy", "cifar100n.npy"]:
                f = inputs / name
                if not f.exists():
                    f.symlink_to((reference / name).resolve())
                assert f.resolve() == (reference / name).resolve()
            truth = SimpleNamespace(train_labels=clean, classes=100, dataset="cifar100")
            annotations = {k: meta["annotations"][k] for k in ("clean", "cifar100n")}
            for case in RATES:
                rate = int(case[3:]) / 100
                old = meta["annotations"][case]
                assert sha(old["full"]) == old["full_sha256"]
                np.testing.assert_array_equal(generate_noise(truth, "sym", rate, 0)[0], np.load(old["full"]))
                rows, _, info, _ = generate_noise(truth, "sym", rate, draw)
                assert np.count_nonzero(rows != clean) == info["noisy_count"] == round(rate * len(clean))
                shared = work.parent / (case + ".npy")
                save_array(shared, rows)
                subset = inputs / (case + ".npy")
                save_array(subset, rows[ids])
                assert sha(shared) != old["full_sha256"]
                annotations[case] = dict(full=str(shared), full_sha256=sha(shared), subset_sha256=sha(subset))
            (inputs / "inputs.json").write_text(json.dumps(dict(meta, annotations=annotations, annotation_draw=draw), indent=2))
    for case in RATES:
        assert sha(ROOT / str(DRAWS[0]) / (case + ".npy")) != sha(ROOT / str(DRAWS[1]) / (case + ".npy"))
    print("Verified two fresh draws, both complete feature banks, clean and human annotation order", flush=True)


def acquire(index):
    draw, bank, case, arm = TASKS[index]
    code = ORIG / "code/run.py"
    assert sha(code) == "d247450bda885e06bdf69096110292878fea0085d49ce3aaf8ce362869a9c40e"
    spec = importlib.util.spec_from_file_location("frozen_control", code)
    ref = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(ref)
    ref.verify(Path(ref.npc.__file__), ref.WRAPPER_SHA)
    ref.WORK = ROOT / str(draw) / bank
    ref.TASKS = [(case, arm)]
    meta = read(ref.WORK / "inputs/inputs.json")
    assert meta["annotation_draw"] == draw
    ref.npc.BANK_HASHES = meta["original_sha256"]
    native_run, native_cli = ref.npc.run, ref.npc.official_cli
    def bounded(args):
        ref.npc.BUDGETS = BUDGETS
        return native_run(args)
    def episodes(official, argv):
        args = list(argv)
        args[args.index("--num_episodes") + 1] = "14"
        return native_cli(official, args)
    ref.npc.run, ref.npc.official_cli = bounded, episodes
    ref.run(0)
    fits = ref.WORK / "runs" / case / arm / "fits"
    assert all((fits / f"{n:05d}" / "paired_metrics.json").is_file() for n in BUDGETS)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("action", choices=["prepare", "acquire"])
    parser.add_argument("index", type=int, nargs="?")
    args = parser.parse_args()
    prepare() if args.action == "prepare" else acquire(args.index)
