"""Check the same acquisition weight one grid step to each side of the leader."""
from pathlib import Path
import hashlib
import json
import sys

HERE=Path(__file__).resolve().parent
SCAN=HERE.parent/"radius_screen_20261212"
CASES=(("simclr","pc_r070"),("imagenet50","pc_r080"),("byol","pc_r070"),("simclr","pc_r060"))


def jobs():
    # BYOL 0.60 and ImageNet50 0.90 have already been measured.
    for c in ("clean","cifar100n"):
        for bank,name in CASES:
            if bank=="imagenet50" and c=="cifar100n":continue
            yield bank,c,name,"cross_pc"


def prepare(cache,stage):
    """Recover the BYOL graph from the pinned threshold matrix. Never edit the scan."""
    from scipy import sparse
    import numpy as np
    for bank,name in CASES:
        src=cache/bank
        scan=json.loads((SCAN/bank/"order_audit.json").read_text())
        item=scan["arms"][name]
        dst=stage/bank/(name+".npz")
        dst.parent.mkdir(parents=True,exist_ok=True)
        if bank=="byol":
            assert name=="pc_r070"
            pins=json.loads((src/"pins.json").read_text())
            assert pins["feature_sha256"]==scan["feature_sha256"]
            path=src/"edge_thresholds.npz"
            assert hashlib.sha256(path.read_bytes()).hexdigest()==pins["graph_sha256"]
            edge=sparse.load_npz(path)
            graph=sparse.csr_matrix((edge.data<=70,edge.indices.copy(),edge.indptr.copy()),shape=edge.shape)
            graph.eliminate_zeros()
            graph.sort_indices()
            assert graph.nnz==item["edges"] and graph.has_canonical_format
            with np.load(SCAN/bank/"orders"/(name+".npz")) as data:
                ids=data["local"]
            gain=np.diff(graph.indptr).copy()
            active=np.ones(graph.shape[0],bool)
            for i in ids:
                assert i==gain.argmax() and gain[i]>0
                neighbors=graph.indices[graph.indptr[i]:graph.indptr[i+1]]
                new=neighbors[active[neighbors]]
                active[new]=False
                gain-=np.bincount(graph[new].indices,minlength=len(gain)).astype(gain.dtype)
            assert len(ids)==1400 and active.sum()==item["uncovered"]
            sparse.save_npz(dst,graph,compressed=False)
        else:
            data=(src/name/"graph.npz").read_bytes()
            assert hashlib.sha256(data).hexdigest()==item["graph_sha256"]
            dst.write_bytes(data)
        print(bank,name,hashlib.sha256(dst.read_bytes()).hexdigest())


if __name__=="__main__":
    if len(sys.argv)==1:
        for row in jobs():print(*row)
    elif sys.argv[1]=="prepare":
        prepare(Path(sys.argv[2]),Path(sys.argv[3]))
    else:
        from otherball import run
        assert (HERE/"nearball.txt").read_text().splitlines()==[" ".join(v) for v in jobs()]
        run(int(sys.argv[1]),"nearball")
