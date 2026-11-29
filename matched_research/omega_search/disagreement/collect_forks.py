"""Combine the eight completed acquisition forks with their paired controls."""
import argparse
import csv
from pathlib import Path

from run import CONDITIONS


def collect(directory, destination):
    combined = []
    required = {"maxherding", "random", "broadcast_js", "entropy", "midpoint_margin", "robust_margin"}
    for condition in CONDITIONS:
        with (directory / f"fork_{condition}.csv").open() as stream:
            rows = list(csv.DictReader(stream))
        if len({(r['start'], r['method']) for r in rows}) != len(rows):
            raise ValueError("Duplicate row")
        for start in (400, 800, 1200, 1600):
            group = [r for r in rows if int(r["start"]) == start]
            arms = {r['method']: float(r['after_accuracy']) for r in group}
            if not required <= arms.keys() or len({r['before_accuracy'] for r in group}) != 1:
                raise ValueError(f"Missing or unpaired methods in {condition} at {start}")
            for row in group:
                if (row['condition'], int(row['end']), int(row['test_count'])) != (condition, start + 100, 10000):
                    raise ValueError("Wrong evaluation")
                for control in ("broadcast_js", "mlp_margin", "maxherding", "midpoint_margin", "random"):
                    row["vs_" + control + "_pp"] = (round(arms[row['method']] - arms[control], 2)
                                                      if control in arms else "")
                combined.append(row)
    with destination.open('w', newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=combined[0], lineterminator="\n")
        writer.writeheader()
        writer.writerows(combined)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('directory', type=Path)
    parser.add_argument('output', type=Path)
    args = parser.parse_args()
    collect(args.directory, args.output)
