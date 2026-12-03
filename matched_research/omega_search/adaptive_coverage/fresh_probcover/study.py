"""Replay the verified paper ProbCover purchases on the prospective noise/head folds."""
import argparse
from pathlib import Path

import numpy as np

import hard_audit
import run_confirm as paired


ROOT = Path(__file__).resolve().parent
RELEASE = paired.P/"cifar100_probcover_all_20261202"
PUBLISHED = paired.P/"cifar100_published_controls_45k_20261129"
METHOD = "probcover"


def order(eligible):
    with np.load(RELEASE/"verified.npz") as gate:
        if (str(gate["source_sha"])!="7be124e6335b3a3be5ac59a5fe5086c32f9a5437cf2f1772815439f29ceb6e92"
                or paired.NATIVE.a.manifests.file_hash(RELEASE/"edges.npz")!=str(gate["edge_sha"])):
            raise ValueError("Changed released ProbCover source or radius graph")
        selected = eligible[gate["local_indices"]]
    with np.load(PUBLISHED/"runs/clean/probcover/fits/02000/global_history.npz") as published:
        np.testing.assert_array_equal(selected,published["global_rows"])
    if len(selected)!=2000 or len(np.unique(selected))!=2000:
        raise ValueError("Incomplete original ProbCover purchases")
    return selected


if __name__=="__main__":
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument("stage",choices=("prepare","fit","replay","collect","collect-nn"))
    cli.add_argument("index",type=int,nargs="?")
    args=cli.parse_args()
    paired.ROOT = hard_audit.ROOT = ROOT
    paired.ORIGINAL = paired.P/"cifar100_probcover_heads_20261202"
    paired.METHOD = hard_audit.METHOD = METHOD
    paired.TASKS = hard_audit.TASKS
    paired.purchased_rows = order
    if args.stage=="prepare":
        paired.prepare()
        order(np.load(paired.ORIGINAL/"inputs/eligible.npy"))
    elif args.stage in ("fit","replay"):
        with np.load(PUBLISHED/"runs/clean/probcover/fits/00100/global_history.npz") as paper:
            first = paper["global_rows"]
        paired.fit(args.index,args.stage=="replay",original_first=first)
    else:
        hard_audit.collect(args.stage=="collect-nn",lambda kind,seed,condition,eligible:order(eligible))
