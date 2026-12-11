"""Retrospective diagnostic for the first 100 labels of completed clean baseline runs."""
import csv
import json
from pathlib import Path
import sys

import numpy as np
from scipy.sparse import csr_matrix, load_npz

PROJECT = Path("/cs/labs/daphna/tomn/projects")
CIFAR = PROJECT / "cifar100_covsplit_20261208"


def first_batch(bank):
    if bank == "imagenet50":
        root = PROJECT / "imagenet50_covsplit_20261208"
        labels = np.load(root / "inputs/clean.npy", mmap_mode="r")
    else:
        root = CIFAR / bank
        files = json.loads((root / "inputs/provenance.json").read_text())["files"]
        labels = np.load(files["train.labels"], mmap_mode="r")
    eligible = np.load(root / "inputs/eligible.npy")
    if bank == "byol":
        pc = PROJECT / "cifar100_probcover_all_20261202"
        edge = np.load(pc / "edges.npz")["edges"]
        graph = csr_matrix((np.ones(edge.shape[1], dtype=bool), edge), shape=(len(eligible),)*2)
        first = {"probcover": np.load(pc / "verified.npz")["local_indices"][:100],
                 "maxherding": np.load(PROJECT / "cifar100_broadcast_margin_20261129/sparse/cache/first.npy")}
        np.testing.assert_array_equal(eligible, np.load(PROJECT/"cifar100_published_controls_45k_20261129/inputs/global_rows.npy"))
    else:
        graph = load_npz(root / "geometry/radius.npz")
        group = "clean" if bank == "imagenet50" else "geometry"
        first = {}
        for method in ("maxherding", "probcover"):
            with np.load(root/"orders"/group/(method+".npz")) as order:
                first[method] = order["local"][:100]
                np.testing.assert_array_equal(eligible[first[method]], order["rows"][:100])
    # The candidate order may still be running. Only read its atomic order artifact.
    if bank == "byol":
        candidate = PROJECT / "covherding_local_ball_20261211/byol/order.npz"
    elif bank == "imagenet50":
        candidate = PROJECT / "imagenet50_local_ball_20261211/orders/clean/local_ball.npz"
    else:
        candidate = PROJECT / "cifar100_local_ball_20261211/transfer" / bank / "orders/geometry/local_ball.npz"
    if candidate.is_file():
        with np.load(candidate) as order:
            first["local_ball"] = order["local"][:100]
            np.testing.assert_array_equal(eligible[first["local_ball"]], order["rows"][:100])
    degree = np.asarray(graph.getnnz(axis=1))
    for method, ids in first.items():
        assert len(ids) == len(np.unique(ids)) == 100
        hist = np.bincount(labels[eligible[ids]])
        p = hist[hist > 0]/len(ids)
        yield dict(bank=bank, method=method, labeled_classes=len(p),
                   effective_classes=np.exp(-(p*np.log(p)).sum()), largest_class_count=hist.max(),
                   pool_median_ball_size=np.median(degree), pool_singleton_fraction=(degree==1).mean(),
                   median_selected_ball_size=np.median(degree[ids]),
                   fraction_pool_covered=np.mean(graph[ids].getnnz(axis=0) > 0))


if __name__ == "__main__":
    rows = [x for bank in ("byol", "simclr", "imagenet50", "barlow", "moco") for x in first_batch(bank)]
    w = csv.DictWriter(sys.stdout, fieldnames=rows[0], lineterminator="\n")
    w.writeheader()
    w.writerows(rows)
