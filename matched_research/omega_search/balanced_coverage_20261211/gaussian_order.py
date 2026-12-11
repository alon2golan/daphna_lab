"""Use the same covered-cluster weight inside the Gaussian MaxHerding marginal."""
import argparse
import heapq
import json
import os
from pathlib import Path

import numpy as np

from select_order import CAMPAIGN, PROJECT


def choose(kernel, budget, graph=None, clusters=None):
    size = len(kernel)
    assert kernel.shape == (size, size) and 0 < budget <= size
    best_similarity = np.zeros(size, dtype=np.float64)
    weights = np.ones(size, dtype=np.float64)
    bounds = np.empty(size)
    for lo in range(0, size, 64):
        bounds[lo:lo+64] = kernel[lo:lo+64].sum(axis=1, dtype=np.float64)
    heap = [(-value, i, 0) for i, value in enumerate(bounds)]
    heapq.heapify(heap)
    if graph is not None:
        assert graph.shape == kernel.shape and clusters.shape == (size,)
        covered = np.zeros(size, dtype=bool)
        cluster_count = np.zeros(clusters.max()+1, dtype=int)
    order = np.empty(budget, dtype=int)
    for step in range(budget):
        while True:
            _, i, stamp = heapq.heappop(heap)
            if stamp == step:
                break
            gain = np.maximum(kernel[i] - best_similarity, 0)
            score = np.sum(gain * weights, dtype=np.float64)
            heapq.heappush(heap, (-score, i, step))
        order[step] = i
        np.maximum(best_similarity, kernel[i], out=best_similarity)
        if graph is not None:
            targets = graph.indices[graph.indptr[i]:graph.indptr[i+1]]
            new = targets[~covered[targets]]
            covered[new] = True
            cluster_count += np.bincount(clusters[new], minlength=len(cluster_count))
            weights = 1.0 / (1.0 + cluster_count[clusters])
        # Coverage increases, while each target weight can only decrease.
        # Thus every stale score is an upper bound, including across batch boundaries.
    return order


def run(bank):
    from scipy.sparse import load_npz

    root = CAMPAIGN / bank
    if bank == "byol":
        archive = PROJECT / "cifar100_covsplit_20261208/byol"
        plan = json.loads((archive / "plan.json").read_text())
        geometry = Path(plan["geometry"])
        original = np.load(PROJECT / "cifar100_broadcast_margin_20261129/sparse/cache/first.npy")
    else:
        archive = (PROJECT / "imagenet50_covsplit_20261208" if bank == "imagenet50"
                   else PROJECT / "cifar100_covsplit_20261208" / bank)
        geometry = archive / "geometry"
        condition = "clean" if bank == "imagenet50" else "geometry"
        with np.load(archive / "orders" / condition / "maxherding.npz") as old:
            original = old["local"][:100].copy()
    eligible = np.load(root / "eligible.npy")
    np.testing.assert_array_equal(eligible, np.load(archive / "inputs/eligible.npy"))
    matrix = np.load(geometry / "rbf.npy", mmap_mode="r")
    unit = choose(matrix, 100)
    np.testing.assert_array_equal(original, unit)
    print("Reproduced 100 original ordered MaxHerding acquisitions", flush=True)
    graph = load_npz(root / "graph.npz").tocsr()
    clusters = np.load(root / "clusters.npy")
    picks = choose(matrix, 1400, graph, clusters)
    assert picks[0] == unit[0] and len(np.unique(picks)) == 1400
    dest = root / "orders"
    dest.mkdir(exist_ok=True)
    temp = dest / "gaussian_balanced_coverage.tmp.npz"
    np.savez(temp, local=picks, rows=eligible[picks])
    os.replace(temp, dest / "gaussian_balanced_coverage.npz")
    print("Verified balanced Gaussian order", len(picks), flush=True)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("bank", choices=["byol","simclr","imagenet50"])
    run(cli.parse_args().bank)
