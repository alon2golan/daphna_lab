"""Distribution of archived JS weights and cumulative overlap with MaxHerding."""
import argparse
import csv
import json
from pathlib import Path

import numpy as np

from run import CONDITIONS, HUMAN, ORIGINAL


def collect(output):
    rows = []
    for condition in CONDITIONS:
        source = HUMAN if condition == "cifar100n" else ORIGINAL
        reference = Path(json.loads((source / "plan.json").read_text())["reference_root"])
        folder = source / "trajectories" / (condition + "_broadcast_js")
        control = reference / "trajectories" / (condition + "_maxherding")
        sources, centers = set(), set()
        for n in range(1, 21):
            file = f"query_{n:02d}.npz"
            if not (folder / file).exists() or not (control / file).exists():
                break
            with np.load(folder / file) as treatment, np.load(control / file) as baseline:
                ids = treatment["indices"]
                control_ids = baseline["indices"]
                if n == 1:
                    np.testing.assert_array_equal(ids, control_ids)
                else:
                    weight = treatment["weights"]
                    if weight.shape != (45000,) or not np.isfinite(weight).all():
                        raise ValueError("Unexpected target weights")
                    q50, q95, q99 = np.quantile(weight, [.5, .95, .99])
                    rows.append(dict(condition=condition, start_budget=100*(n-1),
                                     omega_p50=q50, omega_p95=q95, omega_p99=q99, omega_max=weight.max(),
                                     prior_overlap_fraction=len(sources & centers)/len(sources),
                                     batch_overlap_fraction=len(set(ids) & set(control_ids))/100))
                sources.update(ids)
                centers.update(control_ids)
    with output.open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=rows[0], lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    collect(parser.parse_args().output)
