"""Test how often a new noisy label vector preserves H's 1NN gain over unit."""
from pathlib import Path

import numpy as np
import pandas as pd

import draw_wins


OUTPUT = Path(__file__).resolve().parent
RELEASE = draw_wins.P / "cifar100_released_weight_only_20261203"
SUPPORT = "released_uherding_support"
UNIT = "released_uherding_unit"


def panel(eligible):
    np.testing.assert_array_equal(eligible, np.load(RELEASE / "inputs/eligible.npy"))
    acquisitions = {}
    for method in (SUPPORT, UNIT):
        folder = RELEASE / "orders" / f"clean_{method}"
        record = draw_wins.WORKER.source.read(folder / "complete.json")
        if record["rows"] != 2000 or not record["actual_release_greedy"]:
            raise ValueError(f"Missing complete released source acquisition for {method}")
        selected = np.empty(0, dtype=np.int64)
        for budget in range(100, 2001, 100):
            with np.load(folder / f"query_{budget:04d}/history.npz") as history:
                np.testing.assert_array_equal(history["previous"], selected)
                picked = history["picked"]
                if len(picked) != 100 or not np.isin(picked, history["candidate"]).all():
                    raise ValueError(f"Invalid released purchase batch at {budget}")
                selected = np.r_[selected, picked]
        if len(np.unique(selected)) != 2000:
            raise ValueError("Duplicate purchases")
        acquisitions[method] = eligible[selected]
    np.testing.assert_array_equal(acquisitions[SUPPORT][:100], acquisitions[UNIT][:100])
    return acquisitions, [(SUPPORT, UNIT)]


def verify_original():
    keys = ["condition", "budget"]
    columns = ["condition", "budget", "annotation_sha256", "one_nn"]
    arms = [pd.read_csv(RELEASE / f"geometry_nn_{method}.csv")[columns] for method in (SUPPORT, UNIT)]
    paired = arms[0].merge(arms[1], on=keys + ["annotation_sha256"], validate="one_to_one")
    outcomes = pd.read_csv(OUTPUT / "draw_observed.csv")
    if set(outcomes.method) != {SUPPORT} or set(outcomes.reference) != {UNIT}:
        raise ValueError("Wrong comparison")
    actual = outcomes.merge(paired, on=keys, validate="one_to_one")
    if len(actual) != 170 or len(outcomes) != len(actual) or len(paired) != 200:
        raise ValueError("Incomplete paired noise check")
    np.testing.assert_allclose(actual.actual_pp, actual.one_nn_x - actual.one_nn_y, rtol=0, atol=1e-8)


if __name__ == "__main__":
    draw_wins.run_panel(panel, OUTPUT)
    verify_original()
