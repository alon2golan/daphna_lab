"""One train-only graph update using the residual metric; keep the six-hop vote fixed."""

import argparse
from pathlib import Path

import numpy as np

from prototypes import feature_banks
from score import npc

GRAPH_SHA = "b76897f7fb38c60d56a9865ca7b3acd8aba7d7aa4af0e9eb4e336b29fda7b892"


def knn(train, queries, exclude_self):
    # Keep training self-edges out. Argpartition picks the top k; ranks inside
    # the list have no effect on the unweighted graph vote.
    blocks = []
    for start in range(0, len(queries), 256):
        similarity = queries[start : start + 256] @ train.T
        if exclude_self:
            rows = np.arange(len(similarity))
            similarity[rows, start + rows] = -np.inf
        ids = np.argpartition(similarity, -13, axis=1)[:, -13:]
        blocks.append(np.sort(ids, axis=1).astype(np.int32))
    return np.concatenate(blocks)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for key in ("inputs", "original_graph", "output"):
        p.add_argument(key, type=Path)
    args = p.parse_args()
    if npc.file_sha256(args.original_graph) != GRAPH_SHA:
        raise ValueError("Wrong initial geometry")
    for split in ("train_features", "test_features"):
        if npc.file_sha256(args.inputs / (split + ".npy")) != npc.BANK_HASHES[split]:
            raise ValueError(f"Feature bank mismatch: {split}")
    train, test = (
        np.load(args.inputs / (k + "_features.npy")) for k in ("train", "test")
    )
    with np.load(args.original_graph, allow_pickle=False) as g:
        banks = feature_banks(train, test, g["neighbors"])
    args.output.mkdir(parents=True, exist_ok=True)
    for name in ("plain", "local", "root", "root_global", "root_local"):
        z, v = banks.pop(name)
        target = args.output / (name + ".npz")
        with target.open("xb") as f:
            np.savez_compressed(f, neighbors=knn(z, z, True), heldout=knn(z, v, False))
        print(name, flush=True)
