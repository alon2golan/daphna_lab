"""Audit original ProbCover tie order, then use Gaussian coverage on tied images."""
import argparse
from pathlib import Path

import numpy as np

import density
from density import worker
from selector import Continuation, prepare as sparse_cache
from weight import radius_graph

ROOT = Path(__file__).resolve().parent
METHOD = "gaussian_tie_probcover"


class RadiusCounts:
    def __init__(self, graph):
        self.graph = graph
        self.incoming = graph.tocsc()
        self.covered = np.zeros(graph.shape[1], dtype=bool)
        self.degree = np.asarray(graph.getnnz(axis=1), dtype=np.int64)

    def add(self, image):
        row = self.graph.indptr[image:image+2]
        targets = self.graph.indices[row[0]:row[1]]
        for target in targets[~self.covered[targets]]:
            lo, hi = self.incoming.indptr[target:target+2]
            self.degree[self.incoming.indices[lo:hi]] -= 1
        self.covered[targets] = True
        self.degree[image] = -1

    def best(self):
        highest = self.degree.max()
        if highest < 1:
            raise ValueError("No new radius coverage remains at this experimental budget")
        return np.flatnonzero(self.degree == highest)


def gaussian_gains(state, candidates):
    out = np.empty(len(candidates))
    for k, image in enumerate(candidates):
        col, value = state.entries(image)
        improvement = np.subtract(value, state.coverage[col], dtype=np.float64)
        out[k] = np.maximum(improvement, 0).sum(dtype=np.float64)
    return out


def source():
    with np.load(density.PC / "verified.npz") as gate:
        if (str(gate["source_sha"]) != "7be124e6335b3a3be5ac59a5fe5086c32f9a5437cf2f1772815439f29ceb6e92"
                or worker.a.manifests.file_hash(density.PC / "edges.npz") != str(gate["edge_sha"])):
            raise ValueError("Changed released ProbCover graph or selector")
        return gate["local_indices"]


def purchases(method):
    if method != METHOD:
        raise ValueError(method)
    eligible = np.load(ROOT / "inputs/eligible.npy")
    with np.load(ROOT / f"{method}.npz") as output:
        local, rows = output["local"], output["rows"]
    if len(local) != 2000 or len(np.unique(local)) != 2000 or local.min() < 0 or local.max() >= len(eligible):
        raise ValueError("Incomplete acquisition trajectory")
    np.testing.assert_array_equal(local[:100], source()[:100])
    np.testing.assert_array_equal(rows, eligible[local])
    return rows


def acquire():
    plan = worker.checked_plan(ROOT)
    eligible = np.load(ROOT / "inputs/eligible.npy")
    expected = source()
    with np.load(density.PC / "edges.npz") as edges:
        graph = radius_graph(edges["edges"],len(eligible))
    ordinary = RadiusCounts(graph)
    for picked in expected:
        if ordinary.best()[0] != picked:
            raise ValueError("Plain tie order differs from released ProbCover")
        ordinary.add(picked)
    matrix = worker.similarity(plan)
    geometry = worker.source.read(Path(plan["geometry"]) / "geometry.json")
    cache = ROOT / "cache"
    selected = list(expected[:100])
    if not (cache / "cache.json").is_file():
        sparse_cache(matrix, np.asarray(selected), cache, geometry["files"]["rbf"]["sha256"])
    np.testing.assert_array_equal(np.load(cache / "first.npy"), selected)
    if worker.source.read(cache / "cache.json")["rbf_sha256"] != geometry["files"]["rbf"]["sha256"]:
        raise ValueError("Different Gaussian kernel")
    state = Continuation(cache)
    counts = RadiusCounts(graph)
    for i in selected:
        counts.add(i)
    audit = []
    checked = set()
    while len(selected)<2000:
        tied = counts.best()
        j = int(tied[0])
        if len(tied) > 1:
            scores = gaussian_gains(state, tied)
            j = int(tied[np.argmax(scores)])
            period = len(selected)//500
            if period not in checked:
                current = np.max(matrix[np.asarray(selected)], axis=0)
                np.testing.assert_array_equal(current, state.coverage)
                exact = np.array([np.maximum(np.subtract(matrix[i], current, dtype=np.float64), 0).sum() for i in tied])
                np.testing.assert_allclose(scores, exact, rtol=1e-12, atol=1e-14)
                if tied[np.argmax(exact)] != j:
                    raise ValueError("Sparse Gaussian tie resolution differs from dense")
                checked.add(period)
        audit.append((len(selected)+1, int(counts.degree[j]), len(tied), j != tied[0], j))
        counts.add(j)
        state.add(j)
        selected.append(j)
    chosen = np.array(selected)
    worker.study.save_npz(ROOT/f"{METHOD}.npz",local=chosen,rows=eligible[chosen])
    np.savetxt(ROOT/"ties.csv",np.asarray(audit,dtype=int),fmt="%d",delimiter=",",
               header="purchase,hard_gain,tied_candidates,changed_tie,selected_local",comments="")
    print("Verified 2000 baseline picks; observed",np.sum(np.asarray(audit)[:,2]>1),
          "ties and",np.sum(np.asarray(audit)[:,3]),"changed decisions;",
          len(checked),"periods with dense tie-score verification",flush=True)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("action", choices=("prepare","acquire","nearest","fit","collect"))
    cli.add_argument("index",nargs="?",type=int)
    args = cli.parse_args()
    density.ROOT, density.METHODS, density.purchases = ROOT, (METHOD,), purchases
    if args.action == "prepare":
        density.prepare()
    elif args.action == "acquire":
        acquire()
    elif args.action == "nearest":
        density.nearest(0)
        (ROOT/f"one_nn_{METHOD}.csv").replace(ROOT/"one_nn.csv")
    elif args.action == "fit":
        density.fit(args.index)
    else:
        density.collect()
