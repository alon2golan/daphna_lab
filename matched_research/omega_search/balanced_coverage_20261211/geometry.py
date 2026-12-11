"""Calibrate a strict Euclidean coverage ball using only eligible normalized embeddings."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import shutil

import numpy as np
from scipy import sparse
import sklearn
from sklearn.cluster import KMeans
import torch

P = Path("/cs/labs/daphna/tomn/projects")
CAMP = P / "covherding_balanced_coverage_20261211"
GRID = tuple(i / 20 for i in range(21))
PURITY = .95
BLOCK = 128


def sha(path):
    h = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(8 << 20), b""):
            h.update(block)
    return h.hexdigest()


def source(bank):
    if bank == "imagenet50":
        root = P / "imagenet50_covsplit_20261208"
        features = root / "inputs/bank/train_features.npy"
        expected = json.loads((root / "inputs/bank_hashes.json").read_text())[features.name]
        eligible = root / "inputs/eligible.npy"
        old = root / "geometry/radius.npz"
        graph = sparse.load_npz(old)
        k = 50
    else:
        root = P / ("cifar100_grid_fill_20261201" if bank == "byol" else f"cifar100_covsplit_20261208/{bank}")
        provenance = json.loads((root / "inputs/provenance.json").read_text())
        features = Path(provenance["files"]["train.features"])
        expected = provenance["sha256"]["train.features"]
        eligible = root / "inputs/eligible.npy"
        if sha(eligible) != json.loads((root / "plan.json").read_text())["input_sha256"]["eligible.npy"]:
            raise ValueError("Eligible row checksum mismatch")
        if bank == "byol":
            archive = P / "cifar100_probcover_all_20261202"
            old = archive / "edges.npz"
            with np.load(archive / "verified.npz") as a:
                if str(a["edge_sha"]) != sha(old):
                    raise ValueError("Original edge checksum mismatch")
            recorded = P / "cifar100_published_controls_45k_20261129/inputs/global_rows.npy"
            np.testing.assert_array_equal(np.load(eligible), np.load(recorded))
            n = len(np.load(eligible))
            with np.load(old) as a:
                r, c = a["edges"]
                graph = sparse.csr_matrix((np.ones(len(r), bool), (r, c)), shape=(n,n))
        else:
            old = root / "geometry/radius.npz"
            identity = json.loads((root / "geometry/identity.json").read_text())
            if sha(old) != identity["radius"] or sha(eligible) != identity["eligible_sha"]:
                raise ValueError("Reference geometry mismatch")
            graph = sparse.load_npz(old)
        k = 100
    if sha(features) != expected:
        raise ValueError("Frozen feature checksum mismatch")
    return features, expected, eligible, old, graph.astype(bool).tocsr(), k


def run(bank, device="auto"):
    if device == "auto":
        device = "cuda" if torch.cuda.is_available() else "cpu"
    dest = CAMP / bank
    dest.mkdir(exist_ok=True, parents=True)
    features, feature_sha, ids_file, reference, archived, k = source(bank)
    ids = np.load(ids_file)
    bank_data = np.load(features, mmap_mode="r")
    if ids.ndim != 1 or len(np.unique(ids)) != len(ids) or ids.min() < 0 or ids.max() >= len(bank_data):
        raise ValueError("Invalid eligible row indices")
    if archived.shape != (len(ids), len(ids)):
        raise ValueError("Wrong reference graph size")
    x = np.ascontiguousarray(bank_data[ids])
    norms = np.linalg.norm(x, axis=1, keepdims=True)
    if np.any(norms == 0) or not np.isfinite(norms).all() or x.dtype != np.float32:
        raise ValueError("Invalid frozen embeddings")
    x /= norms
    # Explicit equivalent of select_delta.kmeans for k<=100: k-means++ with n_init="auto" uses one run.
    options = dict(n_clusters=k, init="k-means++", n_init=1, random_state=0, algorithm="lloyd", max_iter=300, tol=1e-4)
    model = KMeans(**options)
    labels = model.fit_predict(x)
    if len(np.unique(labels)) != k:
        raise ValueError("Missing cluster")
    np.save(dest / "clusters.npy", labels)
    shutil.copyfile(ids_file, dest / "eligible.npy")
    print("k-means complete", model.n_iter_, flush=True)
    torch.backends.cuda.matmul.allow_tf32 = False
    z = torch.as_tensor(x, device=device)
    pseudo = torch.as_tensor(labels, device=z.device)
    dmin = np.empty(len(x), dtype=np.float32)
    old_mismatch = 0
    max_threshold_gap = 0.
    for lo in range(0,len(x),BLOCK):
        hi = min(lo + BLOCK, len(x))
        dist = torch.cdist(z[lo:hi], z)
        actual = sparse.csr_matrix((dist < .65).cpu().numpy())
        changed = (actual != archived[lo:hi]).tocoo()
        if changed.nnz:
            a = torch.as_tensor(changed.row.astype(np.int64), device=z.device)
            b = torch.as_tensor(changed.col.astype(np.int64), device=z.device)
            gap = (dist[a,b] - .65).abs().max().item()
            max_threshold_gap = max(gap, max_threshold_gap)
            old_mismatch += changed.nnz
        dist.masked_fill_(pseudo[lo:hi,None] == pseudo[None,:], float("inf"))
        dmin[lo:hi] = dist.min(dim=1).values.cpu().numpy()
    if max_threshold_gap > 2e-5:
        raise ValueError(f"Archived graph differs away from threshold: {old_mismatch} edges, gap {max_threshold_gap}")
    counts = [int(np.count_nonzero(dmin >= np.float32(v))) for v in GRID]
    delta = max(r for r, count in zip(GRID, counts) if count/len(x) >= PURITY)
    if delta == .65:
        graph = archived
        old_coo = graph.tocoo()
        mixed = old_coo.row[labels[old_coo.row] != labels[old_coo.col]]
        archived_purity = 1 - len(np.unique(mixed)) / len(x)
        if archived_purity < PURITY:
            raise ValueError("Archived graph crossed the purity threshold")
    else:
        blocks = []
        for lo in range(0, len(x),BLOCK):
            dist = torch.cdist(z[lo:lo+BLOCK], z)
            blocks.append(sparse.csr_matrix((dist < delta).cpu().numpy()))
        graph = sparse.vstack(blocks, format="csr")
    sparse.save_npz(dest/"graph.npz", graph)
    measured = graph.tocoo()
    mixed = measured.row[labels[measured.row] != labels[measured.col]]
    realized_purity = 1 - len(np.unique(mixed)) / len(x)
    if realized_purity < PURITY or (delta != .65 and len(x) - len(np.unique(mixed)) != counts[GRID.index(delta)]):
        raise ValueError("Saved graph disagrees with purity calibration")
    meta = dict(bank=bank, n=len(ids), radius=delta, delta=delta, purity_target=PURITY, realized_purity=realized_purity,
        purity_curve=[dict(radius=v,pure_count=c,purity=c/len(x)) for v,c in zip(GRID,counts)],
        distance="strict Euclidean < radius on L2-normalized float32 eligible train features, torch.cdist, TF32 disabled",
        kmeans=dict(**options, sklearn_version=sklearn.__version__, iterations=int(model.n_iter_), inertia=float(model.inertia_)),
        torch_version=torch.__version__, device=device, gpu=torch.cuda.get_device_name() if device=="cuda" else None, block_rows=BLOCK,
        features_path=str(features), feature_sha256=feature_sha, eligible_sha256=sha(dest/"eligible.npy"),
        clusters_sha256=sha(dest/"clusters.npy"), graph_sha256=sha(dest/"graph.npz"), edges=graph.nnz,
        reference_065=dict(path=str(reference), sha256=sha(reference), edges=archived.nnz, differing_edges=old_mismatch,
                           max_threshold_distance_error=max_threshold_gap,reused=(delta==.65)))
    tmp=dest/"geometry.tmp"
    tmp.write_text(json.dumps(meta,indent=2)+"\n")
    os.replace(tmp,dest/"geometry.json")
    print(bank, delta, realized_purity, graph.nnz, flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("bank", choices=("byol","simclr","imagenet50","barlow"))
    parser.add_argument("--device", choices=("auto","cpu","cuda"), default="auto")
    args = parser.parse_args()
    run(args.bank, args.device)
