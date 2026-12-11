"""Measure uncertainty on targets still contributing after the shared first batch."""
import csv
import json
import sys
from pathlib import Path

import numpy as np
from scipy.sparse import csr_matrix, load_npz

from curve_readout import BANKS, PROJECT, paths


def measure(bank):
    source = (PROJECT / "imagenet50_covsplit_20261208" if bank == "imagenet50"
              else PROJECT / "cifar100_covsplit_20261208" / bank)
    geometry = source / "geometry"
    eligible = np.load(source / "inputs/eligible.npy")
    if bank == "byol":
        geometry = Path(json.loads((source / "plan.json").read_text())["geometry"])
        np.testing.assert_array_equal(eligible, np.load(geometry / "eligible.npy"))
        edges = np.load(PROJECT / "cifar100_probcover_all_20261202/edges.npz")["edges"]
        graph = csr_matrix((np.ones(edges.shape[1], dtype=bool), edges), shape=(len(eligible),)*2)
    else:
        graph = load_npz(geometry / "radius.npz").tocsr()
    matrix = np.load(geometry / "rbf.npy", mmap_mode="r")
    with np.load(paths(bank, "clean", "linear")) as first:
        selected = first["local"][:100]
    uncovered = graph[selected].getnnz(axis=0) == 0
    h = graph @ uncovered.astype(float)
    eligible_targets = uncovered & (h > 0)
    ranking = np.argsort(-matrix[selected][:, eligible_targets], axis=0, kind="stable")
    m = len(selected)
    rank_probability = -np.diff((np.arange(m-1, -1, -1) / (m-1)) ** m)
    conditions = ["clean", *(f"{t}{r}" for t in ("sym","asym") for r in (20,30,40,50))]
    if bank != "imagenet50":
        conditions.append("cifar100n")
    for c in conditions:
        with np.load(paths(bank, c, "linear")) as order:
            np.testing.assert_array_equal(eligible[selected], order["rows"][:m])
            classes = order["known"][:m][ranking]
        u = rank_probability @ (classes[1:] != classes[:1])
        assert np.all((u >= -1e-12) & (u <= 1+1e-12))
        yield (bank,c,len(u),np.mean(u >= .9),np.mean(u >= .99),
               np.mean(np.abs(2**u / (1+u) - 1)),
               np.mean(np.abs((1+np.log2(1+u)) / (1+u) - 1)))


if __name__ == "__main__":
    out = csv.writer(sys.stdout, lineterminator="\n")
    out.writerow(["bank","condition","uncovered_targets","fraction_ge_90","fraction_ge_99",
                  "mean_relative_weight_change_exp","mean_relative_weight_change_log"])
    for bank in BANKS:
        out.writerows(measure(bank))
