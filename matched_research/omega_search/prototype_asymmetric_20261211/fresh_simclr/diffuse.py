"""Run the same frozen diffusion score on the portable inputs using CPU tensors."""
import csv
import hashlib
import json
import sys

import numpy as np
from scipy.sparse import load_npz, save_npz
from scipy.sparse.linalg import cg
import torch

from measure import BUDGETS, CACHE, FOUR, LAB, ROOT, digest, inputs, membership, store

sys.path[:0] = [str(LAB / "prototype_maxherding_20261211"),
                str(LAB / "prototype_transfer_20261211" / "confirmation"),
                str(LAB / "prototype_diffusion_control_20261211")]
import diffusion


def graph_inputs(train, test):
    source = LAB / "prototype_diffusion_control_20261211" / "diffusion.py"
    pin = digest(source)
    assert pin == "e2eeefe69a016971639c63205d8781ed3067b10980df70acf4b364f435869c74"
    channels = (CACHE / "graph.npz", CACHE / "test_nearest.npz")
    certificate = ROOT / "diffusion_graph.json"
    if certificate.exists() and all(path.is_file() for path in channels):
        data = json.loads(certificate.read_text())
        assert data["code"] == pin and all(digest(p) == data["files"][p.name] for p in channels)
        matrix = load_npz(channels[0])
        with np.load(channels[1]) as q:
            return matrix, q["ids"], q["weights"]
    CACHE.mkdir(exist_ok=True)
    normalize = lambda a: torch.nn.functional.normalize(torch.tensor(np.asarray(a), dtype=torch.float32), dim=1)
    z = normalize(train)
    matrix = diffusion.graph(*diffusion.neighbors(z, z, True))
    scores, ids = diffusion.neighbors(z, normalize(test), False)
    weights = scores / scores.sum(1, keepdims=True)
    save_npz(channels[0], matrix, compressed=False)
    np.savez(channels[1], ids=ids, weights=weights)
    certificate.write_text(json.dumps({
        "code": pin, "device": "cpu", "degree": 50, "graph_entries": matrix.nnz,
        "files": {p.name: digest(p) for p in channels},
    }, indent=2) + "\n")
    return matrix, ids, weights


@torch.inference_mode()
def run():
    torch.set_num_threads(3)
    torch.set_num_interop_threads(1)
    train, test, truth, eligible, order, observed = inputs()
    mat, nearest, weights = graph_inputs(train, test)
    print("Verified graph and extension", mat.shape, mat.nnz, flush=True)
    sparse = torch.sparse_csr_tensor(torch.tensor(mat.indptr, dtype=torch.int32),
                                     torch.tensor(mat.indices, dtype=torch.int32),
                                     torch.from_numpy(mat.data), size=mat.shape)
    nearest, weights = torch.from_numpy(nearest), torch.from_numpy(weights)
    file = ROOT / "diffusion.csv"
    rows = list(csv.DictReader(file.open())) if file.exists() else []
    done = {(p["condition"], int(p["budget"])): p for p in rows}
    for budget in (*FOUR, *(b for b in BUDGETS if b not in FOUR)):
        for case, (draw, pin, labels) in observed.items():
            ids = order[:budget]
            known = labels[ids]
            key = membership(eligible[ids], known)
            if (case, budget) in done:
                row = done[case, budget]
                assert row["membership_key"] == key and row["annotation_sha256"] == pin
                continue
            cls, inv, counts = np.unique(known, return_inverse=True, return_counts=True)
            rhs = torch.zeros((len(train), len(cls)))
            rhs[torch.from_numpy(ids), torch.from_numpy(inv)] = torch.tensor(1. / counts[inv], dtype=torch.float32)
            sol = diffusion.solve(sparse, rhs)
            if not rows:
                expected = cg(mat.astype(np.float64), rhs[:, 0].numpy().astype(np.float64),
                              maxiter=20, rtol=1e-6)[0]
                np.testing.assert_allclose(sol[:, 0].numpy(), expected, rtol=3e-4, atol=3e-6)
                difference = float(np.max(np.abs(sol[:, 0].numpy() - expected)))
                (ROOT / "diffusion_replay.json").write_text(json.dumps({
                    "scope": "float64 SciPy versus stock float32 CPU tensor CG", "condition": case, "budget": budget,
                    "max_abs_difference": difference,
                }, indent=2) + "\n")
            probs = torch.nn.functional.normalize(sol.clamp_min(0), p=1, dim=1)
            pred = torch.cat([(probs[i] * w[:, :, None]).sum(1).argmax(1)
                              for i, w in zip(nearest.split(256), weights.split(256))])
            pred = cls[pred.numpy()]
            rows.append(dict(condition=case, draw=draw, seed=0, budget=budget, annotation_sha256=pin,
                             membership_key=key, test_count=len(truth), diffusion=100*np.mean(pred == truth),
                             prediction_sha256=hashlib.sha256(pred.astype("<i2").tobytes()).hexdigest()))
            store(file, rows)
        print("Complete budget", budget, "measured", len(rows), flush=True)


if __name__ == "__main__":
    run()
