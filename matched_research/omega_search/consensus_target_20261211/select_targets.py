"""One-sided smoothing of eligible targets for full-pool Gaussian MaxHerding."""
import argparse
import json
import os
from pathlib import Path
import tempfile

import numpy as np
from gaussian_order import choose

P = Path("/cs/labs/daphna/tomn/projects")
ROOT = P / "covherding_consensus_target_20261211"
BASE = P / "covherding_balanced_coverage_20261211"
ARM = "consensus_target"
ARCHIVE = {"simclr": P/"cifar100_covsplit_20261208/simclr", "imagenet50": P/"imagenet50_covsplit_20261208"}


def unit(x):
    norms = np.linalg.norm(x, axis=1, keepdims=True)
    if np.any(norms == 0) or not np.isfinite(norms).all():
        raise ValueError("Invalid norm in target construction")
    return x / norms


def nearest_other(kernel, k=13):
    n = len(kernel)
    if kernel.shape != (n,n) or not 1 <= k < n:
        raise ValueError("Invalid neighborhood size")
    neighbors = np.empty((n,k), dtype=np.int32)
    for i in range(n):
        row = kernel[i].copy()
        row[i] = -np.inf
        cutoff = np.partition(row,n-k)[n-k]
        # row IDs ascend; include only the smallest IDs tied at the cutoff.
        above = np.flatnonzero(row > cutoff)
        ties = np.flatnonzero(row == cutoff)[:k-len(above)]
        ids = np.r_[above,ties]
        neighbors[i] = ids[np.lexsort((ids,-row[ids]))]
    return neighbors


def targets(x, neighbors):
    result = np.empty_like(x)
    for lo in range(0,len(x),256):
        ix = slice(lo,lo+256)
        result[ix] = unit(x[ix] + x[neighbors[ix]].mean(axis=1))
    return result


def self_test():
    rng = np.random.default_rng(9)
    x = unit(rng.normal(size=(21,7)))
    x[3:6] = x[2]
    raw = np.exp(-np.sum((x[:,None]-x[None,:])**2,axis=2))
    near = nearest_other(raw)
    for i in range(len(x)):
        expected = sorted((j for j in range(len(x)) if j!=i),key=lambda j:(-raw[i,j],j))[:13]
        np.testing.assert_array_equal(near[i],expected)
    t = targets(x,near)
    for j in range(len(x)):
        v = x[j] + np.mean([x[ix] for ix in near[j]],axis=0)
        np.testing.assert_allclose(t[j],v/np.linalg.norm(v))
    matrix = np.exp(-np.sum((x[:,None]-t[None,:])**2,axis=2))
    def brute(a):
        covered = np.zeros(len(a))
        order = []
        for _ in range(12):
            scores = np.maximum(a-covered,0).sum(axis=1)
            scores[order] = -np.inf
            selected = int(scores.argmax())
            order.append(selected)
            covered = np.maximum(covered,a[selected])
        return order
    np.testing.assert_array_equal(choose(matrix,12),brute(matrix))
    assert not np.array_equal(brute(matrix),brute(matrix.T))
    print("Verified self-exclusion, tied neighbors, target direction, and greedy row scores",flush=True)


def select(bank):
    import torch
    from geometry import sha

    self_test()
    src = ARCHIVE[bank]
    dest = ROOT / bank
    meta = json.loads((BASE/bank/"geometry.json").read_text())
    ids_path = src/"inputs/eligible.npy"
    bank_path = Path(meta["features_path"])
    assert (sha(ids_path),sha(bank_path)) == (meta["eligible_sha256"],meta["feature_sha256"])
    ids = np.load(ids_path)
    x = unit(np.ascontiguousarray(np.load(bank_path,mmap_mode="r")[ids]))
    assert x.dtype == np.float32
    archived = np.load(src/"geometry/rbf.npy",mmap_mode="r")
    original = np.load(src/"geometry/cache/first.npy")
    np.testing.assert_array_equal(choose(archived,100),original)
    print("Replayed 100 original MaxHerding picks", flush=True)
    z = torch.from_numpy(x)
    probe = np.arange(0,len(x),max(1,len(x)//20))
    recomputed = torch.cdist(z[probe],z).square().neg().exp().numpy()
    np.testing.assert_allclose(recomputed,archived[probe],rtol=1e-5,atol=2e-6)
    near = nearest_other(archived)
    t = torch.from_numpy(targets(x,near))
    assert not np.any(near == np.arange(len(x))[:,None])
    # The temporary matrix is candidate-major, includes its actual diagonal and
    # has no mirrored blocks. It is deleted once the full greedy order is saved.
    with tempfile.TemporaryDirectory() as tmp:
        kernel = np.lib.format.open_memmap(Path(tmp)/"kernel.npy",mode="w+",dtype="float32",shape=archived.shape)
        for lo in range(0,len(z),128):
            kernel[lo:lo+128] = torch.cdist(z[lo:lo+128],t).square_().neg_().exp_().numpy()
        kernel.flush()
        np.testing.assert_allclose(kernel[0,:32],np.exp(-np.sum((x[0]-t[:32].numpy())**2,axis=1)),rtol=1e-5,atol=2e-6)
        picks = choose(kernel,1400)
    assert len(picks)==len(np.unique(picks))==1400
    folder = dest/"orders"
    folder.mkdir(exist_ok=True,parents=True)
    tmp = folder/"pending.npz"
    np.savez(tmp,local=picks,rows=ids[picks])
    os.replace(tmp,folder/(ARM+".npz"))
    (dest/"audit.json").write_text(json.dumps(dict(bank=bank,k=13,seed=0,feature_sha256=meta["feature_sha256"],
        eligible_sha256=meta["eligible_sha256"],raw_raw_first100_exact=True,raw_raw_probe_rows=len(probe),
        archived_rbf_sha256=sha(src/"geometry/rbf.npy"),order_sha256=sha(folder/(ARM+".npz"))),indent=2)+"\n")
    print("Saved and checked 1400 acquisitions",flush=True)


if __name__=="__main__":
    cli=argparse.ArgumentParser()
    cli.add_argument("bank",choices=(*ARCHIVE,"test"))
    b=cli.parse_args().bank
    self_test() if b=="test" else select(b)
