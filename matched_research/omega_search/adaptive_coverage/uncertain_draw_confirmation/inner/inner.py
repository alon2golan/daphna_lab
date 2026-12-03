"""Run the frozen outer confirmation with the original inner weight instead."""
import argparse
import csv
from pathlib import Path

import numpy as np

import fresh


ROOT = Path(__file__).resolve().parent
METHOD = "inner_bootstrap_support"


def acquire(index):
    rep, i = divmod(index, len(fresh.native.CONDITIONS))
    head = fresh.paired.HEADS[rep]
    condition = fresh.native.CONDITIONS[i]
    folder = ROOT / "orders" / str(head)
    fresh.support_run.ROOT = folder
    if condition not in ("clean", "cifar100n") and not (folder/f"{condition}_{METHOD}.npz").exists():
        fresh.support_run.acquire(i)
    fresh.order_for("five", head, condition, np.load(folder/"inputs/eligible.npy"))


def collect(only_nn):
    fresh.audit.collect(only_nn, fresh.order_for)
    def rows(name):
        with (ROOT/name).open() as stream:
            data = list(csv.DictReader(stream))
        keys = [(r["scope"],int(r["replicate"]),r["condition"],int(r["budget"]),int(r["seed"]),r["annotation_sha256"],r["membership_key"]) for r in data]
        if len(data) != 140 or len(set(keys)) != 140 or any(r["method"] != METHOD for r in data):
            raise ValueError("Expected 140 verified checkpoints of the frozen inner rule")
        return dict(zip(keys,data))
    peers = rows("one_nn.csv")
    if not only_nn:
        native = rows("accuracy.csv")
        if peers.keys() != native.keys():
            raise ValueError("Native and independent 1NN memberships differ")
        if max(abs(float(peers[k]["one_nn"])-float(native[k]["one_nn"])) for k in native) > .021:
            raise ValueError("Native and independent 1NN scores disagree")


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("action", choices=("prepare","acquire","fit","replay","collect","collect-nn"))
    cli.add_argument("index", nargs="?", type=int)
    args = cli.parse_args()
    fresh.ROOT, fresh.METHOD = ROOT, METHOD
    fresh.setup()
    if args.action == "prepare":
        fresh.prepare()
    elif args.action == "acquire":
        acquire(args.index)
    elif args.action in ("fit", "replay"):
        kind, seed, condition = fresh.paired.TASKS[args.index]
        fresh.paired.purchased_rows = lambda eligible: fresh.order_for(kind, seed, condition, eligible)
        fresh.paired.fit(args.index, args.action == "replay")
    else:
        collect(args.action == "collect-nn")
