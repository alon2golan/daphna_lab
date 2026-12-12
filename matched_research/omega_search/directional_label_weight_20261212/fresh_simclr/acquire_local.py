"""Repeat the frozen target weight on a separate, checked SimCLR annotation draw."""
import argparse
import json
import sys
from pathlib import Path

import numpy as np
from scipy import sparse

HERE = Path(__file__).resolve().parent
LIB = HERE.parent.parent
sys.path.insert(0, str(HERE.parent))
from directions import alignment, verify
sys.path.insert(0, str(LIB / "prototype_jackknife_20261212"))
from orders import DATA, FULL, checked_inputs, gaussian_batch, publish, sha
sys.path.insert(0, str(FULL))
from geometry import raw_geometry

ARMS = ("directional_pc", "directional_max", "shuffled_pc", "shuffled_max")
ORDERED = ("clean", "sym40", "sym20", "sym30", "sym50", "cifar100n", "asym20", "asym30", "asym40", "asym50")
CACHE = Path("/private/tmp/directional-label-simclr-20261212")


def owners(kernel, new, coverage, owner):
    for start in range(0, len(new), 16):
        centers = new[start:start + 16]
        sim = kernel[centers]
        rank = sim.argmax(axis=0)
        value = sim[rank, np.arange(len(owner))]
        higher = value > coverage
        coverage[higher] = value[higher]
        owner[higher] = centers[rank[higher]]


def prepare():
    verify()
    checked_inputs()
    CACHE.mkdir(exist_ok=True)
    kernel, balls, near, corrected = raw_geometry()
    meta = json.loads((FULL / "geometry.json").read_text())
    assert balls.nnz == meta["radius_edges"]
    sparse.save_npz(CACHE / "balls.npz", balls)
    sparse_max = sparse.load_npz(DATA / "unit_positive_edges.npz")
    audits = {}
    for name, geometry in (("probcover", balls), ("maxherding", sparse_max)):
        path = DATA / "orders" / (name + ".npy")
        assert sha(path) == meta["orders"][name]
        expected = np.load(path)
        history = []
        covered = np.zeros(len(kernel))
        for start in range(0, 1400, 100):
            edges = kernel if name == "maxherding" and start == 0 else geometry
            chosen = gaussian_batch(edges, covered, history, np.ones(len(kernel)), 100)
            np.testing.assert_array_equal(chosen, expected[start:start + 100])
            history.extend(chosen)
        audits[name] = dict(matching_selections=len(history), order_sha256=sha(path))
    audit = dict(parents=audits, boundary_pairs_recomputed=near, corrected_edges=corrected,
                 edges=balls.nnz, ball_sha256=sha(CACHE / "balls.npz"))
    (HERE / "replay.json").write_text(json.dumps(audit, indent=2) + "\n")


def run(arm):
    rows, cases = checked_inputs()
    receipt = json.loads((HERE / "replay.json").read_text())
    kernel = np.load(DATA / "kernel.npy", mmap_mode="r")
    parent = "probcover" if arm.endswith("_pc") else "maxherding"
    path = DATA / "orders" / (parent + ".npy")
    assert sha(path) == receipt["parents"][parent]["order_sha256"]
    if parent == "probcover":
        assert sha(CACHE / "balls.npz") == receipt["ball_sha256"]
    edges = sparse.load_npz(CACHE / "balls.npz" if parent == "probcover" else DATA / "unit_positive_edges.npz")
    first = np.load(path)[:100]
    (HERE / "orders").mkdir(exist_ok=True)
    for case in ORDERED:
        _, _, annotation = cases[case]
        dest = HERE / "orders" / f"{case}_{arm}.npz"
        ids = first.copy()
        if dest.is_file():
            with np.load(dest) as prior:
                ids = prior["local"]
                np.testing.assert_array_equal(prior["rows"], rows[ids])
                np.testing.assert_array_equal(prior["known"], annotation[ids])
                np.testing.assert_array_equal(ids[:100], first)
        if len(ids) == 1400:
            continue
        coverage = np.zeros(len(kernel))
        owner = np.full(len(kernel), -1, dtype=np.int32)
        owners(kernel, ids, coverage, owner)
        covered = (edges[ids].getnnz(axis=0) > 0).astype(float) if parent == "probcover" else coverage.copy()
        while len(ids) < 1400:
            obs = annotation[ids]
            w = alignment(kernel, ids, obs, owner, 100, shuffle=arm.startswith("shuffled"))
            if len(np.unique(obs)) < 2 or w[owner != np.arange(len(w))].max(initial=0) < 1e-12:
                w.fill(1.)
            batch = np.asarray(gaussian_batch(edges, covered, ids.tolist(), w, 100))
            assert not np.intersect1d(batch, ids).size and len(np.unique(batch)) == 100
            ids = np.r_[ids, batch]
            owners(kernel, batch, coverage, owner)
            publish(dest, ids, rows, annotation)
        print(arm, case, len(ids), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("mode", choices=("prepare", *ARMS))
    mode = parser.parse_args().mode
    prepare() if mode == "prepare" else run(mode)
