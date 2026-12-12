"""Build the distinct strict-radius graphs in one triangular pass. No annotation is used."""
import json
from pathlib import Path
import sys

import numpy as np
from scipy import sparse

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT.parent/"selection_pilot_20261212"))
import bank as source

RADII = np.arange(45, 101, 5)
CACHE = source.CACHE/ROOT.name


def thresholds(train):
    """For each edge store the first radius percent that strictly exceeds its length."""
    z = np.ascontiguousarray(train, dtype=np.float32)
    z = z/np.linalg.norm(z, axis=1, keepdims=True)
    n = len(z)
    norms = np.sum(z*z, axis=1)
    thresholds = np.asarray(RADII/100, dtype=np.float32)
    blocks = []
    for lo in range(0,n,256):
        hi = min(n,lo+256)
        sim = z[lo:hi] @ z[lo:].T
        # Include a tolerance at screening only. The final comparison stays strict.
        row, col = np.nonzero(sim > .49998)
        sel = col > row
        row, col = row[sel], col[sel]
        d = np.sqrt(np.maximum(norms[lo+row]+norms[lo+col]-2*sim[row,col],0))
        idx = np.searchsorted(thresholds,d,side="right")
        keep = idx < len(RADII)
        values = RADII[idx[keep]].astype(np.uint8)
        blocks.append(sparse.csr_matrix((values,(row[keep],lo+col[keep])),shape=(hi-lo,n)))
        del sim
    upper = sparse.vstack(blocks,format="csr")
    del blocks
    return (upper + upper.T + sparse.eye(n,dtype=np.uint8,format="csr")*int(RADII[0])).tocsr()


def build(bank):
    out = CACHE/bank
    out.mkdir(parents=True, exist_ok=True)
    train = source.validated(bank)[0]
    print(bank,"verified",train.shape,flush=True)
    raw_hash = source.metadata(bank)["feature_sha256"]
    edge = thresholds(train)
    print(bank,edge.nnz,"eligible edges",flush=True)
    dest = out/"edge_thresholds.npz"
    tmp = out/"pending.npz"
    sparse.save_npz(tmp,edge,compressed=False)
    tmp.replace(dest)
    (out/"pins.json").write_text(json.dumps(dict(feature_sha256=raw_hash,
        graph_sha256=source.digest(dest),radii=RADII.tolist()),indent=2)+"\n")


if __name__ == "__main__":
    for bank in sys.argv[1:]:
        build(bank)
