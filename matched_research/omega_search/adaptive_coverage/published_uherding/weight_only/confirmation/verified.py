"""Read completed native folds and validate each checkpoint against its independent 1NN replay."""
import csv
import json
from pathlib import Path


ROOT = Path(__file__).resolve().parent
FIVE = [400, 800, 1200, 1600, 2000]
H, UNIT = "released_uherding_support", "released_uherding_unit"


def read(path):
    with path.open() as handle:
        return list(csv.DictReader(handle))


def completed(root):
    replay = read(root / "one_nn.csv")
    if len(replay) != 140:
        raise ValueError("Missing independent purchase-membership replay")
    expected = {}
    for row in replay:
        series = row["method"], row["scope"], int(row["replicate"]), row["condition"]
        budget = int(row["budget"])
        if budget in expected.setdefault(series, {}):
            raise ValueError("Duplicate independent replay checkpoint")
        expected[series][budget] = row
    if len(expected) != 16:
        raise ValueError("Wrong confirmation design")
    rows = []
    for (method, scope, fold, condition), checkpoints in expected.items():
        if method not in (H, UNIT) or scope not in ("five", "primary") or fold not in (1, 2):
            raise ValueError("Unknown acquisition or fold")
        budgets = list(range(100, 2001, 100)) if scope == "primary" else FIVE
        if sorted(checkpoints) != budgets:
            raise ValueError("Missing planned budget")
        number = (20261231, 20270101)[fold - 1] if scope == "primary" else (101, 202)[fold - 1]
        folder = root / method / scope / str(number)
        finished = folder / f"{condition}.csv"
        if not finished.exists():
            continue
        outcomes = read(finished)
        if [int(row["budget"]) for row in outcomes] != budgets:
            raise ValueError("Incomplete exported neural trajectory")
        for row, budget in zip(outcomes, budgets):
            control = checkpoints[budget]
            if any(row[key] != control[key] for key in (
                    "method", "scope", "condition", "budget", "seed", "annotation_sha256", "noise_draw", "membership_key")):
                raise ValueError("Different seed, annotations or purchase membership")
            path = folder / "trajectories" / f"{condition}_{method}" / f"budget_{budget:04d}" / "metrics.json"
            meta = json.loads(path.read_text())
            if ((meta["membership_key"], meta["annotation_budget"], meta["full_test_count"])
                    != (row["membership_key"], budget, 10000)
                    or abs(float(row["mlp"]) - meta["classifier_accuracy_percent"]) > 1e-7
                    or abs(float(row["one_nn"]) - float(control["one_nn"])) > 0.0200001):
                raise ValueError("Native model result disagrees with its checkpoint or independent nearest neighbor")
            rows.append(dict(row, replicate=fold))
    return rows


if __name__ == "__main__":
    rows = completed(ROOT)
    if rows:
        destination = ROOT / "partial_accuracy.csv"
        temporary = destination.with_suffix(".writing")
        with temporary.open("w", newline="") as stream:
            writer = csv.DictWriter(stream, fieldnames=rows[0], lineterminator="\n")
            writer.writeheader()
            writer.writerows(rows)
        temporary.replace(destination)
    print(len(rows), "verified native checkpoints from whole completed folds")
