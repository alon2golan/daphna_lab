"""Three label-dependent weight substitutions inside the released U-Herding loop."""
from pathlib import Path
import sys

import numpy as np
import torch
import run as release
from intervention import selector
from weight import radius_graph
from weights import target_weights


HERE = Path(__file__).resolve().parent
ORIGINAL = release.ROOT
METHODS = ("released_additive", "released_inner", "released_outer")


def combine(method, graph, relevant, n, bonus):
    b = bonus[relevant]
    if method == "released_additive":
        result = b.copy()
    else:
        induced = graph[relevant][:, relevant]
        opened = (induced[:n].getnnz(axis=0) == 0).astype(float)
        if method == "released_inner":
            result = induced @ (opened * b)
        elif method == "released_outer":
            result = (induced @ opened) * b
        else:
            raise ValueError(method)
    if not result[n:].any():
        result[n:] = 1
    result[:n] = 0
    return result.astype(np.float32)


def main(action, index):
    method = METHODS[index // 10]
    release.METHOD = method
    release.ROOT = HERE / method
    if action == "prepare":
        release.ROOT.mkdir(exist_ok=True)
        for name in ("authors", "released_first_batch.npz"):
            link = release.ROOT / name
            if not link.exists():
                link.symlink_to(ORIGINAL / name)
        release.prepare()
        return
    if action == "collect":
        release.collect()
        return
    plan = release.worker.checked_plan(release.ROOT)
    similarity = release.worker.similarity(plan)
    pc = release.P / "cifar100_probcover_all_20261202"
    with np.load(pc/"verified.npz") as gate:
        if release.worker.a.manifests.file_hash(pc/"edges.npz") != str(gate["edge_sha"]):
            raise ValueError("Radius graph fingerprint changed")
    with np.load(pc/"edges.npz") as edges:
        graph = radius_graph(edges["edges"], len(similarity))
    original_choose = release.choose

    def choose(base, count, rng, features, normalized, dataset, cfg, local, labels, remaining, query):
        bonus = target_weights(similarity, local, labels, "bootstrap")
        hooked = selector(base, graph, "margin", {})

        class Weighted(hooked):
            def effective_weight(self, ordinary):
                if not hasattr(self, "_effective"):
                    np.testing.assert_array_equal(self.relevant_indices[:len(local)], local)
                    v = combine(method, graph, self.relevant_indices, len(local), bonus)
                    self._effective = torch.as_tensor(v, device=ordinary.device).reshape_as(ordinary)
                return self._effective

        return original_choose(Weighted, count, rng, features, normalized, dataset, cfg, local, labels, remaining, query)

    release.choose = choose
    release.run(index % 10)


if __name__ == "__main__":
    main(sys.argv[1], int(sys.argv[2]))
