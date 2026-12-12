"""Bind the archived 95%-purity calibration and the pinned TypiClust release to the new bank."""
import argparse
from functools import partial
import importlib.util
import json
import sys
from pathlib import Path

import numpy as np
from scipy import sparse

from reference_geometry import ROOT, geometry, sha, save_sparse

WEB = Path("/private/tmp/local-bank-recovery-20261212")


def import_path(path, name, expected):
    assert sha(path) == expected
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def calibration(data):
    from sklearn.cluster import KMeans
    import sklearn
    x = np.load(data / "eligible.npy")
    x /= np.linalg.norm(x, axis=1, keepdims=True)
    options = dict(n_clusters=100, init="k-means++", n_init=1, random_state=0, algorithm="lloyd",
        max_iter=300, tol=1e-4)
    km = KMeans(**options)
    labels = km.fit_predict(x)
    assert len(np.unique(labels)) == 100
    tmp = data / "clusters100.pending.npy"
    np.save(tmp, labels)
    tmp.replace(data / "clusters100.npy")
    kernel = np.load(data / "kernel.npy", mmap_mode="r")
    dmin = np.empty(len(x), dtype=np.float64)
    for lo in range(0, len(x), 64):
        slab = kernel[lo:lo+64].copy()
        slab[labels[lo:lo+len(slab), None] == labels[None, :]] = -np.inf
        ii = np.argmax(slab, axis=1)
        dmin[lo:lo+len(slab)] = np.linalg.norm(x[lo:lo+len(slab)]-x[ii], axis=1)
    grid = np.arange(21) / 20
    curve = [int(np.count_nonzero(dmin >= radius)) for radius in grid]
    radius = float(max(r for r,count in zip(grid,curve) if count / len(x) >= .95))
    if radius == .65:
        balls = sparse.load_npz(data / "balls.npz")
    else:
        cut = np.float32(np.exp(-radius*radius))
        blocks = []
        for lo in range(0, len(x), 64):
            slab = kernel[lo:lo+64]
            edges = slab > cut
            ir, ic = np.nonzero(np.abs(slab-cut) < 2e-6)
            if len(ir):
                edges[ir,ic] = np.linalg.norm(x[lo+ir]-x[ic], axis=1) < radius
            blocks.append(sparse.csr_matrix(edges))
        balls = sparse.vstack(blocks, format="csr")
    rr, cc = balls.nonzero()
    actual = len(x)-len(np.unique(rr[labels[rr]!=labels[cc]]))
    assert actual == curve[list(grid).index(radius)]
    save_sparse(data / "calibrated_balls.npz", balls)
    order = geometry.ball(balls, np.empty((len(x),1)), False, 1400)
    geometry.ORDERS = data / "orders"
    geometry.store("pc_calibrated", order)
    receipt = dict(method="ProbCover with published 95% pseudo-label ball purity calibration",
        configured_grid=grid.tolist(), pure_counts=curve, radius=radius, purity=actual/len(x),
        clusters_sha256=sha(data/"clusters100.npy"), kmeans=options, sklearn=sklearn.__version__,
        n_iter=km.n_iter_, graph_sha256=sha(data/"calibrated_balls.npz"), graph_edges=balls.nnz,
        order_sha256=sha(data/"orders/pc_calibrated.npy"), feature_sha256=sha(data/"eligible.npy"))
    return receipt


def typiclust(data):
    sys.path.insert(0, str(WEB/"native_tools"))
    sys.path.insert(0, str(WEB/"typiclust/deep-al"))
    import faiss
    import sklearn
    source = WEB/"typiclust/deep-al/pycls/al/typiclust.py"
    loader = WEB/"typiclust/deep-al/pycls/datasets/utils/features.py"
    published = import_path(source, "published_byol_typiclust",
        "f53ee21251e0d58115a340ba8eb57ca7a1e6b93fcdec0ac14fa13f07d777d229")
    ds = import_path(loader, "published_byol_typi_loader",
        "4f39a05b230490f0d1720c39ac55bd5793461dd039d4e52cf0b521955a69ac79")
    ds.DATASET_FEATURES_DICT["train"]["CIFAR100"] = str(data/"eligible.npy")
    published.ds_utils = ds
    published.MiniBatchKMeans = partial(published.MiniBatchKMeans, n_init=3)
    published.faiss.index_cpu_to_all_gpus = lambda index: index
    faiss.omp_set_num_threads(1)
    cfg = {"DATASET":{"NAME":"CIFAR100"}, "RNG_SEED":0}
    np.random.seed(0)
    chosen = np.empty(0, int)
    remaining = np.arange(45000)
    for b in range(100, 1401, 100):
        sampler = published.TypiClust(cfg, chosen, remaining, 100, is_scan=False)
        q, r = sampler.select_samples()
        np.testing.assert_array_equal(r, np.setdiff1d(remaining,q))
        assert len(np.unique(q))==len(q)==100 and not np.intersect1d(chosen,q).size
        chosen = np.r_[chosen,q]
        remaining = r
        print("TypiClust", b, flush=True)
    geometry.ORDERS = data/"orders"
    geometry.store("typiclust", chosen)
    return dict(method="TypiClust", upstream="4097a71c348f60492ab22be0c4c9da224e637af6",
        source_sha256=sha(source),loader_sha256=sha(loader),backend="FAISS exact IndexFlatL2 CPU",
        faiss=faiss.__version__,sklearn=sklearn.__version__,n_init=3,seed=0,
        order_sha256=sha(data/"orders/typiclust.npy"),feature_sha256=sha(data/"eligible.npy"))


if __name__ == "__main__":
    p=argparse.ArgumentParser()
    p.add_argument("bank",choices=("byol","barlow"))
    p.add_argument("control",choices=("calibration","typiclust"))
    args=p.parse_args()
    measured = {"calibration":calibration,"typiclust":typiclust}[args.control](WEB/args.bank)
    (ROOT/f"{args.bank}_{args.control}.json").write_text(json.dumps(measured,indent=2)+"\n")
    print(measured,flush=True)
