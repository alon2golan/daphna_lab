"""Require the normalized sparse score to reproduce a full dense weighted batch."""
import json
from pathlib import Path
import sys

import numpy as np
from deep_al.vast_noisy.herding_js_followup20261120 import worker

from normalization import sparse_weights


root = Path("/cs/labs/daphna/tomn/projects/cifar100_broadcast_margin_20261129/sparse")
sys.path.insert(0, str(root))
from selector import Continuation


def run():
    study = root.parents[1] / "cifar100_js_followup_20261120/study"
    plan = worker.reference.checked_plan(study)
    matrix = worker.reference.similarity(plan)
    control = Path(plan["reference_root"]) / "trajectories/clean_maxherding"
    state = Continuation(root / "cache")
    for step in (2, 3, 4):
        with np.load(control / f"query_{step:02d}.npz") as r:
            for i in r["local_indices"]:
                state.add(i)
    acquired = np.flatnonzero(state.acquired)
    # Nonconstant target risk chosen without labels, solely for arithmetic validation.
    u = np.random.default_rng(816).uniform(size=len(matrix))
    direct = np.zeros(len(matrix))
    for start in range(0, len(matrix), 128):
        sl = slice(start, start+128)
        g = np.maximum(0, matrix[sl] - state.coverage[sl, None])
        count = np.count_nonzero(g, axis=1)
        total = g.sum(axis=1, dtype=np.float64)
        np.divide(u[sl]*count, total, out=direct[sl], where=total > 0)
    compact = sparse_weights(state, u)
    np.testing.assert_allclose(direct, compact, rtol=1e-12, atol=1e-12)
    picked, gains = state.query(compact)
    original, native = worker.study.query(matrix, acquired, direct)
    np.testing.assert_array_equal(picked, original)
    np.testing.assert_allclose(gains/(len(matrix)-len(acquired)), native, rtol=1e-12, atol=1e-12)
    print(json.dumps(dict(targets=len(matrix), exact_order=len(picked), acquired=len(acquired))))


if __name__ == "__main__":
    run()
