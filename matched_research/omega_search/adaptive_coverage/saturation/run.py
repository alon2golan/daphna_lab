"""Keep the Gaussian selector and only weight targets without a nearby purchase."""
import argparse

import numpy as np

import density
import native
from fixed_history import acquire as fixed_acquisition
from weight import radius_graph


ROOT = native.PROJECTS / "cifar100_saturation_weights_20261203"
METHODS = ("open_target", "sqrt_open_target")


def weights(graph, base, selected):
    covered = np.asarray(graph[selected].getnnz(axis=0)).ravel() > 0
    result = base * ~covered
    return result if np.any(result) else base


def acquire(method):
    eligible = np.load(ROOT / "inputs/eligible.npy")
    with np.load(density.PC / "edges.npz") as edges:
        graph = radius_graph(edges["edges"], len(eligible))
    degree = np.asarray(graph.getnnz(axis=1)).ravel()
    np.testing.assert_array_equal(degree, np.load(ROOT / "degree.npy"))
    base = np.sqrt(degree) if method == "sqrt_open_target" else np.ones(len(degree))
    fixed_acquisition(ROOT, method, lambda selected: weights(graph, base, selected))


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("action", choices=("prepare", "acquire", "fit", "collect"))
    cli.add_argument("index", nargs="?", type=int)
    args = cli.parse_args()
    native.ROOT = density.ROOT = ROOT
    native.METHODS = density.METHODS = METHODS
    if args.action == "prepare":
        density.prepare()
    elif args.action == "acquire":
        acquire(METHODS[args.index])
    elif args.action == "fit":
        density.fit(args.index)
    else:
        density.collect()
