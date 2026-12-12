"""Run the authors' classical DAEM acquisition on the original verified banks."""
import argparse
import csv
import importlib.util
import inspect
import json
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import torch
import grid
import transfer
from exploratory_nn import neighbors
from native import worker
from snapshot_io import use_copied_inputs
from daem_audit import verify
from daem_binding import execute, initial, load

ROOT = Path(__file__).resolve().parent
ARCHIVE = ROOT.parent / "graph_variance_weight_20261211"
SOURCE = ROOT / "authors/UMMD.py"
CASES = ("clean", "sym20", "sym30", "sym40", "sym50", "asym20", "asym30", "asym40", "asym50", "cifar100n")
METHODS = ("published_daem_margin", "random500_control")
BUDGETS = tuple(range(100, 1401, 100))


def write_rows(path, rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".pending")
    with tmp.open("w") as file:
        writer = csv.DictWriter(file, fieldnames=rows[0])
        writer.writeheader()
        writer.writerows(rows)
    tmp.replace(path)


def head_from_observations(raw, unit, labeled, observed, cfg):
    ev = worker.evaluate
    source_path = Path(inspect.getfile(ev.calibrated_margin))
    assert transfer.sha(source_path) == "048aa776af50a9a8f2e04401d401ca22f341ef2a0b238cdb0570f188b75b90dc"
    src = inspect.getsource(ev.calibrated_margin)
    scope = dict(ev.__dict__, logits=lambda model, feats: ev.logits(model, feats, device="cpu"))
    exec(compile(src.replace('"cuda"', '"cpu"'), str(source_path), "exec"), scope)
    with TemporaryDirectory() as directory:
        dest = Path(directory) / "fit"
        _, record = scope["calibrated_margin"](raw, unit, labeled, observed, cfg, dest)
        state = torch.load(dest / "best.pt", map_location="cpu", weights_only=True)["state_dict"]
        head = ev.a.model.MLPClassifierTorch(raw.shape[1], 256, cfg.MODEL.NUM_CLASSES)
        head.load_state_dict(state)
        head.eval()
    return head, float(record["temperature"])


def acquire(bank, case):
    verify(SOURCE)
    transfer.CASES = CASES
    _, src, view, eligible, annotations, _, truth = transfer.archive(bank)
    full_path, pin = annotations[case]
    oracle = worker.AcquiredOracle(full_path, eligible, pin)
    raw = np.load(view / "train_features.npy", mmap_mode="r")
    test = np.load(view / "test_features.npy", mmap_mode="r")
    unit = worker.a.unit_features(raw)
    name = "IMAGENET50" if bank == "imagenet50" else "CIFAR100"
    cls = load(SOURCE, raw, name)
    if bank == "imagenet50":
        cfg = grid.config()
    else:
        use_copied_inputs(worker.evaluate.inputs)
        _, verified, cfg = worker.load_data(src, worker.checked_plan(src))
        np.testing.assert_array_equal(verified, eligible)
    assert (cfg.RNG_SEED, cfg.OPTIM.MAX_EPOCH, cfg.MODEL.NUM_CLASSES) == (0, 300, 50 if bank == "imagenet50" else 100)
    folder = ROOT / bank
    manifest = ARCHIVE / bank / "evaluation_manifest.json"
    info = json.loads(manifest.read_text())
    assert info["annotations"][case][1] == pin
    assert transfer.sha(view / "train_features.npy") == info["feature_sha256"]
    assert transfer.sha(src / "inputs/eligible.npy") == info["eligible_sha256"]
    dest = folder / "evaluation_manifest.json"
    try:
        dest.symlink_to(manifest)
    except FileExistsError:
        assert transfer.sha(dest) == transfer.sha(manifest)
    n_global = len(np.load(annotations["clean"][0], mmap_mode="r"))
    random, rng, torch_state = initial(eligible, n_global)
    chosen, remaining, trace = random[:500].copy(), random[500:].copy(), []
    save = folder / "acquiring" / f"{case}.npz"
    save.parent.mkdir(parents=True, exist_ok=True)
    saved_known = None
    if save.exists():
        with np.load(save) as record:
            chosen, remaining, trace = record["local"], record["remaining"], record["trace"].tolist()
            rng.set_state(("MT19937", record["keys"], int(record["position"]), 0, 0.))
            torch_state = torch.from_numpy(record["torch_rng"])
            assert str(record["annotation"]) == pin
            saved_known = record["known"]
        np.testing.assert_array_equal(chosen[:500], random[:500])
        assert len(np.unique(np.r_[chosen, remaining])) == len(raw)
    known = oracle.query(eligible[chosen])
    if saved_known is not None:
        np.testing.assert_array_equal(known, saved_known)
    while len(chosen) < 1400:
        torch.set_num_threads(2)
        head, native_tau = head_from_observations(raw, unit, chosen, known, cfg)
        torch.set_num_threads(4)
        q, remaining, torch_state, width = execute(cls, name, unit, chosen, remaining, head, "cpu", rng, torch_state)
        assert not np.isin(q, chosen).any()
        chosen = np.r_[chosen, q]
        known = np.r_[known, oracle.query(eligible[q])]
        trace.append((len(chosen), width, native_tau))
        state = rng.get_state()
        worker.study.save_npz(save, local=chosen, remaining=remaining, known=known,
                              annotation=pin, keys=state[1], position=state[2], torch_rng=torch_state.numpy(), trace=np.asarray(trace))
        print(bank, case, "DAEM", len(chosen), width, flush=True)
    random_order = random[:1400]
    random_oracle = worker.AcquiredOracle(full_path, eligible, pin)
    random_known = random_oracle.query(eligible[random_order])
    for method, order, labels in zip(METHODS, (chosen, random_order), (known, random_known)):
        out = folder / "evaluation/orders" / case
        out.mkdir(parents=True, exist_ok=True)
        worker.study.save_npz(out / f"{method}.npz", local=order, rows=eligible[order], known=labels)
        nearest = neighbors(raw, test, order)
        y = np.full(len(unit), -1, int)
        y[order] = labels
        assert np.isin(nearest, order).all()
        scores = [dict(bank=bank, method=method, condition=case, seed=0, budget=b, annotation_sha256=pin,
                       test_count=len(truth), membership_key=worker.study.membership_key(eligible[order[:b]], labels[:b]),
                       one_nn=100*np.mean(y[nearest[i]] == truth)) for i, b in enumerate(BUDGETS)]
        write_rows(folder / "nearest" / f"{case}_{method}.csv", scores)


def fit(bank, case):
    path = ARCHIVE / "evaluate.py"
    spec = importlib.util.spec_from_file_location("pinned_daem_archive_evaluator", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    module.ROOT = ROOT
    module.METHODS = METHODS
    for method in METHODS:
        module.fit(bank, method, case, "full")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("stage", choices=["acquire", "fit", "verify"])
    p.add_argument("bank", choices=["simclr", "imagenet50"])
    p.add_argument("index", type=int, nargs="?", default=0)
    args = p.parse_args()
    cases = CASES[:-1] if args.bank == "imagenet50" else CASES
    if args.stage == "verify":
        verify(SOURCE)
    elif args.stage == "acquire":
        acquire(args.bank, cases[args.index])
    else:
        fit(args.bank, cases[args.index])
