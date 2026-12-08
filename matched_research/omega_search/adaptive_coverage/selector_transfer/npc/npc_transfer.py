"""Run the original NPC controls on alternate, row-verified CIFAR-100 banks."""
import argparse
from pathlib import Path

import numpy as np
import run as controls


P = controls.BASE
SOURCE = controls.WORK
ROOT = P / "cifar100_covsplit_20261208"
BANKS = {"barlow": "barlow_twins", "moco": "mocov2plus", "simclr": "simclr"}
CONDITIONS = ("clean", "cifar100n", "sym20", "sym30", "sym40", "sym50",
              "asym20", "asym30", "asym40", "asym50")
TASKS = [(condition, arm) for condition in CONDITIONS for arm in ("npc", "weighted_npc")]


def prepare(feature, bank):
    old = SOURCE / "inputs"
    work = controls.WORK
    work.mkdir(parents=True, exist_ok=True)
    dest = work / "inputs"
    if dest.exists():
        check_bank(bank)
        controls.check_inputs()
        return
    canonical = controls.OFFICIAL / "inputs"
    for split in ("train", "test"):
        np.testing.assert_array_equal(np.load(bank / f"{split}_targets.npy"),
                                      np.load(canonical / f"{split}_targets.npy"))
    np.testing.assert_array_equal(np.load(bank / "train_targets.npy"), np.load(controls.HUMAN / "clean.npy"))
    controls.verify(controls.HUMAN / "human.npy", controls.HUMAN_SHA)
    controls.verify(old / "global_rows.npy", controls.ELIGIBLE_SHA)
    ids = np.load(old / "global_rows.npy")
    previous = controls.read(old / "inputs.json")
    assert previous["annotations"]["cifar100n"]["full_sha256"] == controls.HUMAN_SHA
    np.testing.assert_array_equal(np.load(old / "cifar100n.npy"), np.load(controls.HUMAN / "human.npy")[ids])
    stage = work / "preparing_inputs"
    stage.mkdir(exist_ok=True)
    for filename in ["global_rows.npy", "superclasses.json", "train_targets.npy", "test_targets.npy",
                     *[c + ".npy" for c in CONDITIONS]]:
        if not (stage / filename).exists():
            (stage / filename).symlink_to(old / filename)
    np.save(stage / "train_features.npy", np.load(bank / "train.npy", mmap_mode="r")[ids])
    if not (stage / "test_features.npy").exists():
        (stage / "test_features.npy").symlink_to(bank / "test.npy")
    source_sha = bank_hashes(bank)
    meta = dict(previous, bank=str(bank), original_sha256=source_sha, representation=feature,
                bank_sha256={k: controls.npc.file_sha256(stage / f"{k}.npy") for k in source_sha})
    controls.npc.write_json(stage / "inputs.json", meta)
    stage.rename(dest)


def bank_hashes(bank):
    return {f"{s}_{kind}": controls.npc.file_sha256(bank / (s + suffix))
            for s in ("train", "test") for kind, suffix in (("features", ".npy"), ("targets", "_targets.npy"))}


def check_bank(bank):
    sources = bank_hashes(bank)
    if sources != controls.read(controls.WORK / "inputs/inputs.json")["original_sha256"]:
        raise ValueError("Transferred source feature bank changed")
    controls.npc.BANK_HASHES = sources


def export(feature, index):
    condition, method = TASKS[index]
    folder = controls.WORK / "runs" / condition / method / "fits"
    eligible = np.load(controls.WORK / "inputs/global_rows.npy")
    oracle = np.load(controls.WORK / "inputs" / f"{condition}.npy")
    previous = np.empty(0, dtype=int)
    for b in range(100, 2001, 100):
        with np.load(folder / f"{b:05d}" / "fit_inputs.npz") as fit:
            local, known = fit["acquired_indices"], fit["observed_labels"]
        if len(local) != b or np.unique(local).size != b or local.min() < 0 or local.max() >= len(eligible):
            raise ValueError("NPC order contains invalid or duplicate rows")
        np.testing.assert_array_equal(previous, local[:-100])
        np.testing.assert_array_equal(oracle[local], known)
        previous = local.copy()
    out = ROOT / feature / "orders" / condition
    out.mkdir(exist_ok=True, parents=True)
    tmp = out / f"{method}.pending.npz"
    np.savez(tmp, rows=eligible[local], local=local, known=known)
    tmp.replace(out / f"{method}.npz")


if __name__ == "__main__":
    cli = argparse.ArgumentParser()
    cli.add_argument("feature", choices=BANKS)
    cli.add_argument("action", choices=("prepare", "run"))
    cli.add_argument("index", type=int, nargs="?")
    a = cli.parse_args()
    controls.verify(Path(controls.npc.__file__), controls.WRAPPER_SHA)
    controls.verify(Path(controls.__file__), "d247450bda885e06bdf69096110292878fea0085d49ce3aaf8ce362869a9c40e")
    bank = Path("/cs/labs/daphna/itai.david/representations_bank") / ("cifar-100_" + BANKS[a.feature])
    if a.feature == "simclr":
        bank = ROOT / "simclr_bank"
    controls.WORK = ROOT / a.feature / "npc_reference"
    controls.TASKS = TASKS
    if a.action == "prepare":
        prepare(a.feature, bank)
    else:
        check_bank(bank)
        controls.run(a.index)
        export(a.feature, a.index)
