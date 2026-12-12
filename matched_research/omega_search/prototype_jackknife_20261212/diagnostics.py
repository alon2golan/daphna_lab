"""Inspect the frozen acquisitions and their weight concentration after selection."""
import csv

import numpy as np

from orders import CASES, DATA, METHODS, ROOT, brute, checked_inputs, unit, weights


def save(name, rows):
    with (ROOT / name).open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def main():
    ids, annotations = checked_inputs()
    x = unit(np.load(DATA / "eligible.npy").astype(float))
    x = unit(x - x.mean(0))
    clean = annotations["clean"][2]
    base = np.load(DATA / "orders/maxherding.npy")
    coverage, weight_rows, real_replays = [], [], []
    for c in CASES:
        observed = annotations[c][2]
        for name in (*METHODS, "maxherding"):
            if name == "maxherding":
                order = base
            else:
                with np.load(ROOT / "orders" / f"{c}_{name}.npz") as f:
                    order = f["local"]
                    np.testing.assert_array_equal(ids[order], f["rows"])
            assert len(np.unique(order)) == len(order) == 1400
            for b in (100, 400, 800, 1400):
                picked = order[:b]
                coverage.append(dict(condition=c, method=name, budget=b, true_classes=len(np.unique(clean[picked])),
                    observed_classes=len(np.unique(observed[picked])), incorrect=int(np.sum(observed[picked]!=clean[picked])),
                    overlap_max=len(np.intersect1d(picked, base[:b]))))
            if name == "jackknife" and c in ("clean", "sym50"):
                for b in (100, 400, 800, 1300):
                    chosen = order[:b]
                    w, _ = weights(x, x[chosen], observed[chosen], x[chosen] @ x.T)
                    if b in (100, 400):
                        # These fixed target positions span the bank and include labeled and unlabeled examples.
                        test_ids = np.unique(np.r_[np.linspace(0, len(x)-1, 31, dtype=int), chosen[:3]])
                        exact = brute(x[test_ids], x[chosen], observed[chosen])
                        np.testing.assert_array_equal(exact, w[test_ids])
                        real_replays.append(dict(condition=c, labeled=b, verified_target_counts=len(test_ids),
                                                 explicit_deleted_classifiers=b,
                                                 explicit_predictions=b*len(test_ids)))
                    weight_rows.append(dict(condition=c, labeled=b, zero_fraction=(w == 0).mean(),
                                            median=float(np.median(w)), mean=w.mean(), maximum=w.max(),
                                            q95=float(np.quantile(w, .95)), singleton_classes=int(np.sum(
                                                np.unique(observed[chosen],return_counts=True)[1] == 1))))
    save("acquisition_diagnostics.csv", coverage)
    save("weight_diagnostics.csv", weight_rows)
    save("real_deletion_checks.csv", real_replays)


if __name__ == "__main__":
    main()
