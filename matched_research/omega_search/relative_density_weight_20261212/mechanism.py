"""Retrospective association between geometric weights and local class agreement."""
import json

import numpy as np
import pandas as pd
from scipy.stats import spearmanr

from orders import ROOT, unit
from score import data, save


def measure(bank):
    _, train, _, _, observed = data(bank)
    x = unit(train).astype(np.float64)
    squared_norm = np.einsum("ij,ij->i", x, x)
    labels = observed["clean", 0 if bank == "cifar" else -1][0]
    folder = ROOT / bank
    geom = json.loads((folder / "geometry.json").read_text())
    if any(geom[m]["unit_replay"] != 1400 for m in ("probcover", "maxherding")):
        raise ValueError("Run only after acquisitions are finished")
    omega = np.load(folder / "weights.npy")
    # The sample and the ten bins are fixed without accessing any labels. Each
    # bin gets the same number of targets. Pool class labels are evaluated afterward.
    order = np.lexsort((np.arange(len(omega)), omega))
    rng = np.random.default_rng(20261212)
    output = []
    for decile, bucket in enumerate(np.array_split(order, 10), 1):
        indices = np.sort(rng.choice(bucket, 250, replace=False))
        for start in range(0, len(indices), 24):
            ids = indices[start:start+24]
            # z comes from approximately unit float32 rows; retain the actual norms.
            squared = squared_norm[None, :] + squared_norm[ids, None] - 2*x[ids]@x.T
            for target, distances in zip(ids, squared):
                distances[target] = np.inf
                limit = np.partition(distances, 12)[12]
                possible = np.flatnonzero(distances <= limit + 2e-12)
                d = np.linalg.norm(x[possible] - x[target], axis=1)
                near = possible[np.lexsort((possible, d))[:13]]
                output.append(dict(decile=decile, weight=omega[target],
                                   matching_neighbors=int((labels[near] == labels[target]).sum())))
    measured = pd.DataFrame(output)
    table = measured.groupby("decile").agg(targets=("weight", "size"), mean_weight=("weight", "mean"),
                                            same_class_neighbors=("matching_neighbors", "sum")).reset_index()
    table["same_class_share"] = table.same_class_neighbors / (13 * table.targets)
    save(folder / "neighbor_purity.csv", table)
    corr = spearmanr(measured.weight, measured.matching_neighbors).statistic
    print(bank, "sampled local class agreement", table.same_class_share.iloc[[0, -1]].tolist(),
          "rank correlation", corr, flush=True)


if __name__ == "__main__":
    import sys
    measure(sys.argv[1])
