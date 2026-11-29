"""Projection-residual target weights for native batch-herding on fixed pool draws."""
import argparse
import csv
import hashlib
import importlib.util
import json
from pathlib import Path
import sys

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "weights"))
from pilot import NATIVE_GEOMETRY, load_inputs


def add_anchors(kernel, basis, new):
    """Append orthogonal coordinates for a batch and return squared projection residuals."""
    cross = kernel[:, new].astype(np.float64)
    if basis.shape[1]:
        cross -= basis @ basis[new].T
    gram = cross[new]
    block = np.linalg.cholesky((gram + gram.T) / 2)
    extra = np.linalg.solve(block, cross.T).T
    basis = np.column_stack((basis, extra))
    omega = 1 - np.einsum("ij,ij->i", basis, basis)
    if np.min(omega) < -1e-6:
        raise ArithmeticError(f"Negative variance {np.min(omega)}")
    return basis, np.maximum(0., omega)


def sha(array):
    return hashlib.sha256(np.asarray(array, dtype="<i8").tobytes()).hexdigest()


def run(args):
    manifest = json.loads((HERE.parents[1] / "human_grid/annotation_manifest.json").read_text())
    for name in ("clean", "human"):
        if hashlib.sha256((args.human / f"{name}.npy").read_bytes()).hexdigest() != manifest[f"{name}_sha256"]:
            raise ValueError("Changed human annotations")
    train, test, truth, labels = load_inputs(args.bank, args.archive, args.human)
    source = args.archive / "geometry.py"
    if hashlib.sha256(source.read_bytes()).hexdigest() != NATIVE_GEOMETRY:
        raise ValueError("Changed native selector")
    spec = importlib.util.spec_from_file_location("native_geometry", source)
    native = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(native)
    eligible = np.load(args.archive / "inputs/eligible.npy")
    pool = np.sort(np.random.default_rng(args.seed).choice(eligible, 5000, replace=False))
    pool_sha = sha(pool)
    z = train[pool]
    kernel = np.exp(-np.maximum(0., 2 - 2*(z @ z.T)))
    np.fill_diagonal(kernel, 1.)
    tst = test @ z.T
    uniform, _ = native.dense_select(kernel, [], None, 2000, np.ones(len(pool)))
    with args.output.open("x", newline="", buffering=1) as f:
        out = csv.writer(f)
        out.writerow(("pool_seed","pool_sha256","method","condition","budget","one_nn","acquired_order_sha256"))
        for method in ("maxherding","nearest","all_anchors"):
            acquired = uniform[:100].copy()
            basis = np.empty((len(pool), 0))
            new = acquired
            for budget in range(100, 2001, 100):
                if method == "maxherding":
                    acquired = uniform[:budget]
                elif budget > 100:
                    if method == "nearest":
                        omega = 1 - np.square(kernel[acquired].max(axis=0).astype(np.float64))
                    else:
                        basis, omega = add_anchors(kernel, basis, new)
                    new, _ = native.dense_select(kernel, acquired, None, 100, omega)
                    acquired = np.r_[acquired, new]
                pred = pool[acquired[np.argmax(tst[:,acquired], axis=1)]]
                order = sha(pool[acquired])
                for cond, observed in labels.items():
                    accuracy = 100*np.mean(observed[pred] == truth)
                    out.writerow((args.seed, pool_sha, method, cond, budget, accuracy, order))
            print(args.seed, method, flush=True)


if __name__ == "__main__":
    p=argparse.ArgumentParser(description=__doc__)
    for name in ("bank","archive","human"):
        p.add_argument(name,type=Path)
    p.add_argument("seed",type=int)
    p.add_argument("output",type=Path)
    run(p.parse_args())
