"""One virtual prototype observation in the existing MaxHerding diffusion readout."""
import argparse
import ast
import csv
import hashlib
import json
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
from scipy import sparse
import torch
import torch.nn.functional as F
from tqdm import tqdm
from prior import extend, prototype_probabilities, shrink

ROOT = Path(__file__).resolve().parent
FRESH = ROOT.parent / "prototype_asymmetric_20261211/fresh_simclr"
sys.path.insert(0, str(FRESH))
import measure
import diffuse as replay

CACHE = Path("/private/tmp/prototype-prior-diffusion-20261212")
AUTHORS = Path("/private/tmp/cs-authors-20261212/outcome_correlation.py")
CS_REVISION = "b910314a59270984f5e249462ee3faa815fc9a0c"
CS_SHA = "b34528d8a571beb16385035c99c7957e351e0a6ed201ba463d03f5415eefa22e"


def prepare():
    train, test, _, _, _, _ = measure.inputs()
    CACHE.mkdir(exist_ok=True)
    _, banks = measure.geometry(train, test, ROOT / "geometry.json")
    assert (ROOT / "geometry.json").read_bytes() == (FRESH / "geometry.json").read_bytes()
    for method in ("global", "local"):
        for split, array in zip(("train", "test"), banks[method]):
            np.save(CACHE / f"{method}_{split}.npy", array)
    torch.set_num_threads(3)
    z = F.normalize(torch.tensor(np.asarray(train), dtype=torch.float32), dim=1)
    values, neighbors = replay.diffusion.neighbors(z, z, True)
    n = len(z)
    graph = sparse.csr_matrix((values.ravel(), neighbors.ravel(),
                               np.arange(0, values.size + 1, values.shape[1])), shape=(n, n))
    graph = graph + graph.T
    degrees = np.asarray(graph.sum(axis=1)).ravel()
    assert np.all(degrees > 0) and not graph.diagonal().any()
    root = sparse.diags(1 / np.sqrt(degrees))
    symmetric = (root @ graph @ root).tocsr()
    matrix, _, _ = replay.graph_inputs(train, test)
    diff = matrix - (sparse.eye(n, dtype=np.float32, format="csr") - .99 * symmetric)
    np.testing.assert_allclose(diff.data, 0, rtol=0, atol=2.e-7)
    sparse.save_npz(CACHE / "symmetric.npz", symmetric, compressed=False)
    sparse.save_npz(CACHE / "column_normalized.npz", (graph @ sparse.diags(1 / degrees)).tocsr(),
                    compressed=False)
    files = {path.name: measure.digest(path) for path in sorted(CACHE.iterdir()) if path.is_file()}
    (ROOT / "inputs.json").write_text(json.dumps({
        "local_bank_manifest_sha256": measure.digest(measure.PORTABLE / "manifest.json"),
        "prototype_geometry_sha256": measure.digest(ROOT / "geometry.json"),
        "reconstructed_graph_difference": float(np.max(np.abs(diff.data), initial=0)),
        "csr_entries": graph.nnz, "cache_files": files,
    }, indent=2) + "\n")


def authors_correct_and_smooth():
    source = AUTHORS
    if not source.exists():
        import urllib.request
        url = f"https://raw.githubusercontent.com/CUAI/CorrectAndSmooth/{CS_REVISION}/outcome_correlation.py"
        with urllib.request.urlopen(url) as response:
            payload = response.read()
        assert hashlib.sha256(payload).hexdigest() == CS_SHA
        source = CACHE / "outcome_correlation.py"
        source.write_bytes(payload)
    assert measure.digest(source) == CS_SHA
    code = source.read_text()
    names = {"pre_residual_correlation", "pre_outcome_correlation", "general_outcome_correlation",
             "double_correlation_autoscale"}
    namespace = {"torch":torch, "F":F, "tqdm":tqdm}
    for node in ast.parse(code).body:
        if isinstance(node, ast.FunctionDef) and node.name in names:
            exec(compile(ast.get_source_segment(code, node), str(source), "exec"), namespace)
    return namespace["double_correlation_autoscale"]


def csr(matrix):
    return torch.sparse_csr_tensor(torch.tensor(matrix.indptr, dtype=torch.int32),
                                   torch.tensor(matrix.indices, dtype=torch.int32),
                                   torch.from_numpy(matrix.data), size=matrix.shape)


def check_shrink():
    seed = torch.tensor([[1., 0.], [0., .5], [0., .5]])
    prior = torch.tensor([[0., 1.], [.5, 0.], [.5, 0.]])
    counts = torch.tensor([[1., 2.]])
    expected = torch.tensor([[.5, 1/3], [.25, 1/3], [.25, 1/3]])
    torch.testing.assert_close(shrink(seed, prior, counts), expected)
    torch.testing.assert_close(shrink(seed, seed, counts), seed)
    torch.testing.assert_close(shrink(seed, prior, counts).sum(0), torch.ones(2))


def cs_output(fn, base, y, ids, correction, alpha_c, smooth, alpha_s, steps):
    split = dict(train=torch.from_numpy(ids), valid=torch.zeros(0, dtype=torch.long),
                 test=torch.zeros(0, dtype=torch.long))
    _, smoothed = fn(SimpleNamespace(y=y), base, split, correction, alpha_c, steps,
                     smooth, alpha_s, steps, train_only=True, device="cpu", display=False)
    assert smoothed.shape == base.shape and torch.isfinite(smoothed).all()
    return smoothed


@torch.inference_mode()
def run(group, four_only, threads):
    check_shrink()
    torch.set_num_threads(threads)
    torch.set_num_interop_threads(1)
    train, test, truth, eligible, order, seen = measure.inputs()
    pin = json.loads((ROOT / "inputs.json").read_text())["cache_files"]
    def load(name):
        path = CACHE / name
        assert measure.digest(path) == pin[name]
        return sparse.load_npz(path) if name.endswith(".npz") else np.load(path, mmap_mode="r")
    matrix, indices, weights = replay.graph_inputs(train, test)
    system = csr(matrix)
    indices, weights = torch.from_numpy(indices), torch.from_numpy(weights)
    global_bank = tuple(load(f"global_{p}.npy") for p in ("train", "test"))
    local_bank = tuple(load(f"local_{p}.npy") for p in ("train", "test")) if group == "local" else None
    if group == "cs":
        correct_smooth = authors_correct_and_smooth()
        symmetric, column = csr(load("symmetric.npz")), csr(load("column_normalized.npz"))
    with (FRESH / "diffusion.csv").open() as source:
        originals = {(r["condition"], int(r["budget"])):r for r in csv.DictReader(source)}
    with (FRESH / "accuracy.csv").open() as source:
        heads = {(r["condition"], int(r["budget"])):r for r in csv.DictReader(source)}
    file = ROOT / (group + ".csv")
    records = list(csv.DictReader(file.open())) if file.is_file() else []
    existing = {(r["condition"], int(r["budget"])) for r in records}
    budgets = measure.FOUR if four_only else (*measure.FOUR, *(b for b in measure.BUDGETS if b not in measure.FOUR))
    for budget in budgets:
        for case, (draw, label_hash, labels) in seen.items():
            if (case, budget) in existing:
                continue
            ids = order[:budget]
            yy = labels[ids]
            classes, inv, counts = np.unique(yy, return_inverse=True, return_counts=True)
            keyed = measure.membership(eligible[ids], yy)
            original = originals[case, budget]
            head = heads[case, budget]
            assert head["membership_key"] == original["membership_key"] == keyed and original["annotation_sha256"] == label_hash
            prior_probs, test_probs, direct_class = prototype_probabilities(*(local_bank or global_bank), ids, counts, inv)
            direct_prediction = classes[direct_class]
            direct = 100*np.mean(direct_prediction == truth)
            np.testing.assert_allclose(direct, float(head["local" if group == "local" else "global"]), rtol=0, atol=1e-6)
            prior = prior_probs / prior_probs.sum(0, keepdim=True)
            count = torch.from_numpy(counts).to(torch.float32)
            seed = torch.zeros_like(prior_probs)
            seed[torch.from_numpy(ids), torch.from_numpy(inv)] = torch.tensor(1/counts[inv], dtype=torch.float32)
            torch.testing.assert_close(prior.sum(0), torch.ones(len(counts)), atol=2e-6, rtol=0)
            def readout(rhs):
                return extend(replay.diffusion.solve(system, rhs), indices, weights)
            scores = {}
            if group == "primary":
                original_probs = readout(seed)
                pred = classes[original_probs.argmax(1).numpy()]
                assert hashlib.sha256(pred.astype("<i2").tobytes()).hexdigest() == original["prediction_sha256"]
                scores["primary"] = readout(shrink(seed, prior, count))
                scores["post_blend"] = (original_probs + test_probs) / 2
            elif group == "local":
                scores["local_prior"] = readout(shrink(seed, prior, count))
            elif group == "adaptive_controls":
                scores["uniform_prior"] = readout(shrink(seed, 1/len(train), count))
                scores["pooled_count"] = readout(shrink(seed, prior, float(np.mean(counts))))
            elif group == "constant_controls":
                scores["half"] = readout((seed + prior) / 2)
                scores["prior_only"] = readout(prior)
            else:
                y = torch.zeros((len(train), 1), dtype=torch.long)
                y[torch.from_numpy(ids), 0] = torch.from_numpy(inv)
                scores["cs_matched"] = extend(cs_output(correct_smooth, prior_probs, y, ids, symmetric, .99,
                                                       symmetric, .99, 20), indices, weights)
                scores["cs_published"] = extend(cs_output(correct_smooth, prior_probs, y, ids, column, .87,
                                                         symmetric, .81, 50), indices, weights)
            row = dict(condition=case, draw=draw, seed=0, budget=budget, annotation_sha256=label_hash,
                       membership_key=keyed, test_count=len(truth))
            if group == "primary":
                row["prototype_graph_disagreements"] = int(np.sum(direct_prediction != pred))
                row["correct_by_either"] = int(np.sum((direct_prediction == truth) | (pred == truth)))
            for name, probs in scores.items():
                assert torch.isfinite(probs).all()
                prediction = classes[probs.argmax(1).numpy()]
                row[name] = 100 * np.mean(prediction == truth)
            records.append(row)
            measure.store(file, records)
        print(group, budget, len(records), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("group", choices=["prepare", "primary", "local", "adaptive_controls", "constant_controls", "cs"])
    parser.add_argument("--four", action="store_true")
    parser.add_argument("--threads", type=int, default=3)
    args = parser.parse_args()
    if args.group == "prepare":
        prepare()
    else:
        run(args.group, args.four, args.threads)
