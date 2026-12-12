"""Run the registered shared-candidate ProbCover test on original geometries."""
import argparse
import hashlib
import json
from pathlib import Path
import sys

import numpy as np

HERE = Path(__file__).resolve().parent
LIB = HERE.parent.parent
METHODS = ("shared_pc", "independent_pc")
NEIGHBORS = {
    "byol": "9596aab84159cd19467093d47064f5ce85a0f9a4eb5523790606a16d4315bec4",
    "simclr": "b0b1091e9b9aa94fb59ae83b6a638a142c88f625ff3c5fdf20f23509e74ac7a4",
    "imagenet50": "7f62eca644252292886ba85656f1304823232d9561622d028101c483857ccc56",
}


def orders(bank):
    sys.path[:0] = [str(HERE.parent), str(LIB / "graph_variance_weight_20261211")]
    from order import raw_inputs, load_source, sha
    from ball_vote import probcover_weighted
    from weight import check, score

    check()
    _, balls, eligible, _, ref, audit = raw_inputs(bank)
    neighbor_dir = LIB / "npc_region_agreement_20261212" / bank
    pinned = json.loads((neighbor_dir / "geometry.json").read_text())
    assert all(pinned[k] == v for k, v in audit.items())
    path = neighbor_dir / "neighbors.npy"
    assert sha(path) == pinned["neighbors_sha256"] == NEIGHBORS[bank]
    near = np.load(path, allow_pickle=False)
    n = len(eligible)
    assert near.shape == (n, 13) and (near != np.arange(n)[:, None]).all()
    assert near.min() >= 0 and near.max() < n
    pc = load_source("cifar100_probcover_all_20261202/run.py", "fixed_radius_reference",
                     "1752cae4a82b87f5d9c80c61f6e059a5bc2f021e9f0ffc88eb57ccbb33e02b17")
    original, _ = pc.selectors()
    weighted, counts = probcover_weighted(pc.PUB / "sources/prob_cover.py")
    pairs = np.stack(balls.nonzero())
    out = HERE / bank
    (out / "orders").mkdir(parents=True, exist_ok=True)
    audit.update(arms={}, neighbors_sha256=sha(path))
    for method in ("unit", *METHODS):
        hist = np.empty(0, dtype=np.int64)
        covered = np.zeros(n)
        steps = []
        for b in range(0, 1400, 100):
            w = np.ones(n) if method == "unit" or not b else score(
                balls, covered, hist, near, independent=method == "independent_pc")
            before = counts["fallback"]
            batch = np.asarray(pc.query(original, weighted, pairs, hist, w), dtype=np.int64)
            if method == "unit":
                np.testing.assert_array_equal(pc.query(original, None, pairs, hist, w), batch)
            if not b or method == "unit":
                np.testing.assert_array_equal(batch, ref[b:b+100])
            covered[balls[batch].indices] = 1
            hist = np.r_[hist, batch]
            steps.append(dict(budget=b+100, mean_weight=float(w.mean()), covered=int(covered.sum()),
                              zero_gain_fallbacks=counts["fallback"] - before,
                              parent_overlap=int(np.intersect1d(hist, ref[:b+100]).size)))
        assert len(hist) == len(set(hist)) == 1400
        rows = eligible[hist]
        np.savez_compressed(out / "orders" / f"{method}.npz", local=hist, rows=rows)
        audit["arms"][method] = dict(unit_replay=1400, steps=steps,
            order_sha256=hashlib.sha256(rows.astype("<i8").tobytes()).hexdigest())
        print(bank, method, steps[-1], flush=True)
    (out / "order_audit.json").write_text(json.dumps(audit, indent=2) + "\n")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("stage", choices=("order", "prepare", "fit", "full"))
    parser.add_argument("bank", choices=NEIGHBORS)
    parser.add_argument("task", nargs="?", type=int)
    args = parser.parse_args()
    if args.stage == "order":
        orders(args.bank)
        return
    # Keep acquisition dependencies outside the original classifier process.
    sys.path.insert(0, str(LIB / "provisional_agreement_20261212"))
    import measure
    measure.ROOT = HERE
    measure.METHODS = METHODS
    grid = measure.load_evaluator()
    if args.stage == "prepare":
        measure.prepare(grid, args.bank)
        return
    primary = {"clean", "cifar100n"}
    cases = sorted(grid.cases(args.bank), key=lambda c: c not in primary)
    method, case = [(m, c) for c in cases for m in METHODS][args.task]
    scope = "full" if args.stage == "full" or case in primary else "screen"
    grid.fit(args.bank, method, case, scope)


if __name__ == "__main__":
    main()
