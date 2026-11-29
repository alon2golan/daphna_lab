"""Run a matched NPC trajectory and score its frozen readouts in the same Slurm task."""
import argparse
from pathlib import Path

import numpy as np
import acquisition
import geo_fit
import run_official as npc
from fresh import WRAPPER_SHA
from prototypes import predict
from score import run_case, unit, verified_fit
import json
import csv

PROJECTS = Path("/cs/labs/daphna/tomn/projects")
OFFICIAL = PROJECTS / "cifar_matched_npc_20261127"
INPUTS = OFFICIAL / "inputs"
GRAPH = PROJECTS / "cifar_npc_cap_exact_20261128/results/geometry.npz"
CONDITIONS = ["clean", *[f"{kind}{rate}" for kind in ("sym", "asym") for rate in (20, 30, 40, 50)]]
SYNTHETIC = [(cond, seed, arm) for seed in (83, 84, 85) for cond in CONDITIONS for arm in ("runs", "weighted")]
HUMAN = [
    ("cifar100n", seed, arm) for seed in range(74, 83)
    for arm in (("runs",) if seed < 77 else ("runs", "weighted", "credit", "support") if seed < 80 else ("runs", "weighted"))
]


def human_labels(work):
    original = np.load(work.parent / "inputs/clean.npy").reshape(-1)
    bank = np.load(INPUTS / "train_targets.npy").reshape(-1)
    np.testing.assert_array_equal(original, bank)
    human = np.load(work.parent / "inputs/human.npy").reshape(-1)
    if human.shape != (50000,) or human.dtype.kind not in "iu" or human.min() != 0 or human.max() != 99:
        raise ValueError("Invalid CIFAR-100N annotation vector")
    actual_rate = float(np.mean(bank != human))

    def observed(clean, condition, seed, successor):
        np.testing.assert_array_equal(clean, original)
        return human.astype(np.int64, copy=True)

    npc.observed_labels = observed
    # The release accepts sym/asym as config values. The adapter supplies every actual observation.
    npc.noise_spec = lambda cond: ("sym", actual_rate)
    return npc.array_sha256(human.astype("<i8"))


def run(grid, task, work):
    cond, seed, arm = (SYNTHETIC if grid == "synthetic" else HUMAN)[task]
    if npc.file_sha256(Path(npc.__file__)) != WRAPPER_SHA:
        raise ValueError("Wrong native NPC wrapper")
    digest = None
    if grid == "human":
        digest = human_labels(work)
        npc.BUDGETS = (100, 200, 300, 400, 800, 1200, 1600, 2000)
    case = f"{cond}_s{seed}"
    run = work / arm / case
    release_cli = npc.official_cli

    def cli(release, argv):
        if arm == "weighted":
            argv = list(argv)
            argv[argv.index("--al") + 1] = "weighted_npc"
        elif arm in ("credit", "support"):
            acquisition.install_target_weights(arm)
        npc.write_json(run / "actual_cli.json", argv)
        return release_cli(release, argv)

    npc.official_cli = cli
    npc.run(argparse.Namespace(condition=cond, seed=seed, smoke=False, inputs=INPUTS, output=run,
                               upstream=OFFICIAL / f"active_learning_with_label_noise-{npc.UPSTREAM_COMMIT}"))
    npc.write_json(run / "experiment.json", dict(condition=cond, seed=seed, arm=arm, human_annotation_sha256=digest))
    if arm in ("credit", "support"):
        return
    run_case(argparse.Namespace(runs=work/arm, seeds=[seed], conditions=[cond], inputs=INPUTS, graph=GRAPH,
                                output=run/"readouts.csv"))
    train, test = (unit(np.sqrt(np.load(INPUTS / (key+"_features.npy")) + 1e-6)) for key in ("train","test"))
    truth = np.load(INPUTS/"test_targets.npy")
    with (run/"pt_ncm.csv").open("x") as f:
        writer = csv.writer(f)
        writer.writerow(("budget","pt_ncm_pct","prediction_sha"))
        for record in json.loads((run/"summary.json").read_text())["cells"]:
            ids, y = verified_fit(run,record)
            pred = predict(train,test,ids,y,euclidean=True)
            writer.writerow((record["budget"],100*np.mean(pred==truth),npc.array_sha256(pred.astype("<i8"))))
    if grid == "human" and arm == "runs" and 77 <= seed <= 79:
        npc.CONDITIONS = (cond,)
        geo_fit.run(argparse.Namespace(work=work,official=OFFICIAL,runs=work/arm,graph=GRAPH,first_seed=seed,task=0))


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("grid", choices=("synthetic","human"))
    p.add_argument("task", type=int)
    p.add_argument("work", type=Path)
    a = p.parse_args()
    run(a.grid,a.task,a.work)
