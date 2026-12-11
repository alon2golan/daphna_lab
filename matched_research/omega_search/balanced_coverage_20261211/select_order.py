"""Change one score in the pinned ProbCover selector. Both arms share the calibrated graph."""
import argparse
import ast
import hashlib
import importlib.util
import json
from pathlib import Path

import numpy as np

PROJECT = Path("/cs/labs/daphna/tomn/projects")
CAMPAIGN = PROJECT / "covherding_balanced_coverage_20261211"
PIN = "7be124e6335b3a3be5ac59a5fe5086c32f9a5437cf2f1772815439f29ceb6e92"


def balanced_degree(edges, covered, cluster):
    counts = np.bincount(cluster[covered], minlength=cluster.max() + 1)
    weight = 1.0 / (1.0 + counts)
    return np.bincount(edges.x, weights=weight[cluster[edges.y.to_numpy()]], minlength=len(cluster))


def selectors():
    spec = importlib.util.spec_from_file_location("published_pc", PROJECT / "cifar100_probcover_all_20261202/run.py")
    pc = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(pc)
    published, _ = pc.selectors()
    path = pc.PUB / "sources/prob_cover.py"
    assert hashlib.sha256(path.read_bytes()).hexdigest() == PIN
    source = path.read_text()
    klass = next(node for node in ast.parse(source).body if isinstance(node, ast.ClassDef) and node.name == "ProbCover")
    method = next(node for node in klass.body if isinstance(node, ast.FunctionDef) and node.name == "select_samples")
    function = ast.get_source_segment(source, method)
    before = "np.bincount(cur_df.x, minlength=len(self.relevant_indices))"
    assert function.count(before) == 1
    function = function.replace(before, "balanced_degree(cur_df, covered_samples, self.omega)")
    namespace = dict(np=np, balanced_degree=balanced_degree)
    exec(compile(function, "<ProbCover with covered-cluster weights>", "exec"), namespace)
    return pc, published, namespace["select_samples"]


def run(bank):
    from scipy.sparse import load_npz

    root = CAMPAIGN / bank
    graph = load_npz(root / "graph.npz").tocsr()
    clusters = np.load(root / "clusters.npy")
    eligible = np.load(root / "eligible.npy")
    archive = PROJECT / "imagenet50_covsplit_20261208" if bank == "imagenet50" else PROJECT / "cifar100_covsplit_20261208" / bank
    np.testing.assert_array_equal(eligible, np.load(archive / "inputs/eligible.npy"))
    n = len(eligible)
    assert graph.shape == (n,n) and graph.has_canonical_format and graph.diagonal().all() and graph.data.all()
    assert clusters.shape == (n,) and clusters.dtype.kind in "iu" and clusters.min() == 0
    assert len(np.unique(clusters)) == (50 if bank == "imagenet50" else 100)
    coo = graph.tocoo()
    edges = np.stack((coo.row, coo.col))
    origins = np.zeros(n, dtype=int)
    pc, published, balanced = selectors()
    target = root / "orders"
    target.mkdir(exist_ok=True)
    control = None
    for arm, scoring in (("pc_calibrated", None), ("pc_balanced_coverage", balanced)):
        selected = np.empty(0, dtype=int)
        for b in range(100,1401,100):
            picks = pc.query(published, scoring, edges, selected, clusters)
            if scoring is None and b <= 200:
                # With a single group every active target has the same positive weight.
                np.testing.assert_array_equal(pc.query(published, balanced, edges, selected, origins), picks)
            selected = np.concatenate((selected, picks))
            assert np.unique(selected).size == b
        if control is None:
            control = selected
        else:
            assert control[0] == selected[0]
        pc.save_npz(target / f"{arm}.npz", local=selected, rows=eligible[selected])
    changed = {b: int(len(np.setdiff1d(selected[:b],control[:b]))) for b in (100,400,800,1400)}
    print(json.dumps(dict(bank=bank, calibrated_source=PIN, changed_images=changed)), flush=True)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("bank", choices=["byol","simclr","imagenet50"])
    run(cli.parse_args().bank)
