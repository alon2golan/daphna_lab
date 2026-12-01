"""Export only measured accuracies from paired, source-verified acquisition trials."""
import argparse
import csv
import hashlib
import json
from pathlib import Path

import numpy as np


PROJECTS = Path("/cs/labs/daphna/tomn/projects")
STOCK = PROJECTS / "cifar100_herding_20261119/study"
FOLLOWUP = PROJECTS / "cifar100_js_followup_20261120/study"
HUMAN = PROJECTS / "cifar100n_expansion_20261129"
MARGINS = PROJECTS / "cifar100_broadcast_margin_20261129"
BACKUPS = PROJECTS / "cifar100_omega_bootstrap_20261129"
COMPLETION = PROJECTS / "cifar100_grid_fill_20261201"
NEW_RATES = ("sym40", "asym40")
SPLIT_FILLS = ("clean", "sym20", "asym20", "asym30", "asym50")
CONDITIONS = ("clean", "sym20", "sym30", "sym50", "asym20", "asym30", "asym50", "cifar100n")
METHODS = ("maxherding", "uherding", "js", "broadcast_js", "rank_broadcast", "split_js", "risk_only",
           "midpoint_margin", "robust_margin", "second", "bootstrap",
           "broadcast_js_05", "broadcast_js_07", "broadcast_js_10")


def folder(condition, method):
    name = f"{condition}_{method}"
    if condition in NEW_RATES or (method == "split_js" and condition in SPLIT_FILLS):
        root = COMPLETION
    elif method == "split_js":
        root = PROJECTS / "cifar100_split_native_20261129"
    elif method in ("robust_margin", "midpoint_margin", "rank_broadcast"):
        root = MARGINS / name
    elif method in ("second", "bootstrap"):
        root = BACKUPS
        replay = PROJECTS / "cifar100_risk_native_20261129/trajectories" / name
        if condition == "cifar100n" and method == "bootstrap" and (replay / "budget_0100/metrics.json").exists():
            return replay
    elif method == "risk_only":
        root = PROJECTS / "cifar100_risk_native_20261129"
    elif method == "broadcast_js":
        root = HUMAN / "herding/js" if condition == "cifar100n" else FOLLOWUP
    elif method.startswith("broadcast_js_"):
        root = HUMAN / "herding/extension" if condition == "cifar100n" else PROJECTS / "cifar100_js_broadcast_depths_20261129/study"
    else:
        root = HUMAN / "herding/reference" if condition == "cifar100n" else STOCK
    return root / "trajectories" / name


def export(output):
    plan = json.loads((STOCK / "plan.json").read_text())
    human = json.loads((HUMAN / "herding/reference/plan.json").read_text())
    pools = {**plan["noises"], "cifar100n": human["noises"]["cifar100n"]}
    conditions = CONDITIONS
    completion_plan = COMPLETION / "plan.json"
    if completion_plan.exists():
        additions = json.loads(completion_plan.read_text())
        if additions["seed"] != plan["seed"]:
            raise ValueError("Completion grid uses a different seed")
        pools.update({condition: additions["noises"][condition] for condition in NEW_RATES})
        conditions += NEW_RATES
    eligible = np.load(STOCK / "inputs/eligible.npy")
    with np.load(folder("clean", "maxherding") / "query_01.npz") as query:
        initial = query["indices"]
    out = []
    for condition in conditions:
        supplied = pools[condition]
        path = Path(supplied["observed_path"])
        if hashlib.sha256(path.read_bytes()).hexdigest() != supplied["observed_sha256"]:
            raise ValueError(f"Changed annotation pool {path}")
        annotations = np.load(path)
        for method in METHODS:
            trial = folder(condition, method)
            scores = sorted(trial.glob("budget_*/metrics.json"))
            if not scores:
                continue
            with (trial / "acquisitions.csv").open() as handle:
                queries = list(csv.DictReader(handle))
            ids = np.array([int(row["row_index"]) for row in queries])
            labels = np.array([int(row["observed_annotation"]) for row in queries])
            np.testing.assert_array_equal(ids[:100], initial)
            np.testing.assert_array_equal(labels, annotations[ids])
            if len(ids) != len(np.unique(ids)) or not np.isin(ids, eligible).all():
                raise ValueError(f"Invalid acquisition set {trial}")
            for file in scores:
                r = json.loads(file.read_text())
                b = r["annotation_budget"]
                if (r["condition"], r["method"], r["full_test_count"]) != (condition, method, 10000):
                    raise ValueError(f"Wrong evaluation {file}")
                if b > len(ids) or b != int(file.parent.name.split("_")[-1]):
                    raise ValueError(f"Unmatched budget {file}")
                key = hashlib.sha256()
                for values in (ids[:b], labels[:b]):
                    ordered = np.ascontiguousarray(values, dtype=np.int64)
                    key.update(str(ordered.shape).encode())
                    key.update(ordered.tobytes())
                if key.hexdigest() != r["membership_key"]:
                    raise ValueError(f"Classifier trained on a different label history at {file}")
                out.append(dict(condition=condition, method=method, seed=plan["seed"], budget=b,
                                mlp=r["classifier_accuracy_percent"], one_nn=r["accuracy_1nn_percent"],
                                membership_key=r["membership_key"], annotation_sha256=supplied["observed_sha256"]))
    with output.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(out[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(out)
    print(f"{len(out)} verified accuracy rows")


def export_direct(output):
    paths = (PROJECTS / "omega_uncertainty_20261129/ranking").glob("direct_*.csv")
    combined = []
    for path in sorted(paths):
        with path.open() as handle:
            records = list(csv.DictReader(handle))
        if not records:
            continue
        condition, method = records[0]["condition"], records[0]["method"]
        reference = json.loads((folder(condition, "maxherding") / "budget_0100/metrics.json").read_text())
        first = records[0]
        if (first["membership_key"] != reference["membership_key"]
                or abs(float(first["one_nn"]) - reference["accuracy_1nn_percent"]) > .021):
            raise ValueError(f"Unmatched start for {path}")
        for index, r in enumerate(records, 1):
            if (r["method"], r["condition"], int(r["budget"]), int(r["test_count"])) != (method, condition, 100*index, 10000):
                raise ValueError(f"Unexpected trajectory row in {path}")
        combined.extend(records)
    if combined:
        with output.open("w", newline="") as handle:
            writer = csv.DictWriter(handle, fieldnames=list(combined[0]), lineterminator="\n")
            writer.writeheader()
            writer.writerows(combined)
    print(f"{len(combined)} verified standalone accuracy rows")


def export_sparse(output):
    root = MARGINS / "sparse"
    gate = json.loads((root / "verified.json").read_text())
    if len(gate["matched"]) != 76:
        raise ValueError("The native selection replay is incomplete")
    rows = []
    for file in sorted((root / "results").glob("*/metrics.csv")):
        with file.open() as handle:
            measured = list(csv.DictReader(handle))
        for i, r in enumerate(measured, 1):
            cond, method = r["condition"], r["method"]
            if (file.parent.name, int(r["budget"]), int(r["test_count"])) != (f"{cond}_{method}", 100*i, 10000):
                raise ValueError(f"Invalid 1NN trajectory {file}")
            native = folder(cond, method) / f"budget_{100*i:04d}/metrics.json"
            if i == 1:
                native = folder(cond, "maxherding") / "budget_0100/metrics.json"
            if native.exists():
                checkpoint = json.loads(native.read_text())
                if (r["membership_key"] != checkpoint["membership_key"]
                    or abs(float(r["one_nn"])-checkpoint["accuracy_1nn_percent"]) > .021):
                    raise ValueError(f"Sparse and native evaluations differ at {native}")
            rows.append(r)
    if rows:
        with output.open("w", newline="") as handle:
            writer = csv.DictWriter(handle, fieldnames=list(rows[0]), lineterminator="\n")
            writer.writeheader()
            writer.writerows(rows)
    print(f"{len(rows)} verified sparse-continuation 1NN rows")


def export_published(output):
    root = PROJECTS / "cifar100_published_controls_45k_20261129"
    meta = json.loads((root / "inputs/inputs.json").read_text())
    eligible = np.load(STOCK / "inputs/eligible.npy")
    rows = []
    for condition, source in meta["annotations"].items():
        annotations = np.load(source["full"])
        trials = {m:root / "runs" / condition / m for m in ("npc", "weighted_npc", "probcover")}
        transfer = PROJECTS / "cifar100_npc_bootstrap_weight_45k_20261129"
        for mode in ("risk_only","additive"):
            trials[f"npc_{mode}"] = transfer / mode / "runs" / condition / "npc"
        for method, trial in trials.items():
            previous = np.empty(0, dtype=int)
            for path in sorted((trial / "fits").glob("*/paired_metrics.json")):
                r = json.loads(path.read_text())
                if (r["condition"], r["method"], r["test_count"], r["seed"]) != (condition, method, 10000, 0):
                    raise ValueError(f"Unexpected comparison at {path}")
                if r["annotation_sha256"] != source["full_sha256"] or r["eligible_sha256"] != meta["eligible_sha256"]:
                    raise ValueError("Unmatched annotator or acquisition pool")
                with np.load(r["global_history"]) as history:
                    ids, kept = history["global_rows"], history["kept"]
                    np.testing.assert_array_equal(ids[:len(previous)], previous)
                    np.testing.assert_array_equal(annotations[ids], history["observed_labels"])
                    if method.startswith("npc_"):
                        init = trials["npc"] / "fits/00100/global_history.npz"
                        if not init.exists():
                            continue
                        with np.load(init) as first:
                            np.testing.assert_array_equal(ids[:100], first["global_rows"])
                            np.testing.assert_array_equal(history["observed_labels"][:100], first["observed_labels"])
                    if len(ids) != r["budget"] or len(np.unique(ids)) != len(ids) or not np.isin(ids, eligible).all() or kept.shape != ids.shape or kept.sum() != r["kept"]:
                        raise ValueError("Invalid purchased or retained rows")
                    previous = ids
                rows.append({k:r[k] for k in ("condition", "method", "budget", "one_nn_all", "one_nn_kept",
                                              "released_linear", "kept", "annotation_sha256", "filtered_readout_protocol")})
    if rows:
        with output.open("w", newline="") as handle:
            writer = csv.DictWriter(handle, fieldnames=list(rows[0]), lineterminator="\n")
            writer.writeheader()
            writer.writerows(rows)
    print(f"{len(rows)} verified published-control rows")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    group = parser.add_mutually_exclusive_group()
    group.add_argument("--direct", action="store_true")
    group.add_argument("--sparse", action="store_true")
    group.add_argument("--published", action="store_true")
    args = parser.parse_args()
    if args.direct:
        export_direct(args.output)
    elif args.sparse:
        export_sparse(args.output)
    elif args.published:
        export_published(args.output)
    else:
        export(args.output)
