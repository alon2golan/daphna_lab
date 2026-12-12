"""Validate the sparse replay and cached graphs without retuning any radius."""
import json

import numpy as np
import pandas as pd
from scipy import sparse

from geometry import CACHE, ROOT, RADII, source, thresholds
from sweep import greedy, graph_at


def dense_reference(g):
    open_targets = np.ones(len(g),dtype=bool)
    history = []
    while open_targets.any():
        best = int(g[:,open_targets].sum(axis=1).argmax())
        assert g[best,open_targets].any()
        history.append(best)
        open_targets[g[best]] = False
    return history


def test_small():
    rng = np.random.default_rng(1139)
    for n in (3,41,300):
        graph = rng.random((n,n)) < .15
        np.fill_diagonal(graph,True)
        for g in (graph, graph|graph.T, np.eye(n,dtype=bool), np.ones((n,n),bool)):
            acquired, remaining = greedy(sparse.csr_matrix(g))
            np.testing.assert_array_equal(acquired,dense_reference(g))
            assert remaining==0
    sample = rng.normal(size=(301,7)).astype(np.float32)
    sample[0] = sample[1]
    codes = thresholds(sample)
    z = sample / np.linalg.norm(sample,axis=1,keepdims=True)
    distances = np.linalg.norm(z[:,None]-z[None,:],axis=2)
    for radius in RADII:
        mask = graph_at(codes,radius).toarray()
        np.testing.assert_array_equal(mask,distances < np.float32(radius/100))


def check_bank(bank):
    folder = CACHE/bank
    train,_,raw,eligible,*_ = source.validated(bank)
    audit = json.loads((ROOT/bank/"order_audit.json").read_text())
    controls = pd.read_csv(ROOT/bank/"accuracy.csv")
    codes = sparse.load_npz(folder/"edge_thresholds.npz")
    distance_checks=[]
    for name,arm in audit["arms"].items():
        with np.load(ROOT/bank/"orders"/(name+".npz")) as h:
            local = h["local"]
            np.testing.assert_array_equal(eligible[local],h["rows"])
        cells=controls[controls.method==name]
        assert cells.empty==(len(local)<1400)
        if "graph_sha256" in arm:
            path = folder/name/"graph.npz"
            assert source.digest(path)==arm["graph_sha256"]
            graph = sparse.load_npz(path)
            np.testing.assert_array_equal(greedy(graph)[0],local)
            assert graph.nnz==arm["edges"]
        if arm["archived"]:
            built=graph_at(codes,int(round(arm["radius"]*100)))
            fixed=raw if arm["radius"]==.65 else sparse.load_npz(source.CACHE/"calibration"/bank/"graph.npz")
            rows,cols=(built!=fixed).nonzero()
            assert len(rows)==arm["boundary_edge_differences"]
            for i,j in zip(rows,cols):
                a,b=train[[i,j]].astype(float)
                gap=abs(np.linalg.norm(a/np.linalg.norm(a)-b/np.linalg.norm(b))-arm["radius"])
                assert gap<2e-5
                distance_checks.append(float(gap))
    print(bank,len(controls),"paired scores, boundary edges",len(distance_checks),"max radius gap",
          max(distance_checks,default=0))


if __name__=="__main__":
    test_small()
    for bank in ("byol","simclr","imagenet50"):
        check_bank(bank)
