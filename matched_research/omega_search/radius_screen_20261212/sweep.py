"""Exploratory clean-test radius tuning. All scores here use cosine 1NN."""
import hashlib
import json
import sys

import numpy as np
import pandas as pd
from scipy import sparse

from geometry import CACHE, RADII, ROOT, source
from report import nearest


def greedy(graph, count=1400, symmetric=False):
    """Each target's reverse list gets subtracted exactly once when it is covered."""
    graph = graph.tocsr()
    assert graph.has_canonical_format and graph.diagonal().all()
    rev = graph if symmetric else graph.T.tocsr()
    scores = np.diff(graph.indptr).copy()
    open_target = np.ones(graph.shape[0],dtype=bool)
    selected = []
    for step in range(count):
        i = scores.argmax()
        if scores[i] == 0:
            assert not open_target.any()
            break
        js = graph.indices[graph.indptr[i]:graph.indptr[i+1]]
        fresh = js[open_target[js]]
        assert len(fresh) == scores[i] and len(fresh) > 0
        open_target[fresh] = False
        if len(fresh)==1:
            j = fresh[0]
            scores[rev.indices[rev.indptr[j]:rev.indptr[j+1]]] -= 1
        else:
            scores -= np.bincount(rev[fresh].indices,minlength=len(scores)).astype(scores.dtype)
        assert scores[i]==0
        selected.append(i)
    assert len(set(selected))==len(selected)
    return np.array(selected,dtype=np.int64),int(open_target.sum())


def graph_at(edge, radius):
    g = sparse.csr_matrix((edge.data <= radius,edge.indices.copy(),edge.indptr.copy()),shape=edge.shape)
    g.eliminate_zeros()
    g.sort_indices()
    return g


def score(bank, radius, ids, data):
    train, _, _, eligible, labels, test, truth = data
    annotation = source.metadata(bank)["annotations"]
    nn = nearest()(train,test,ids)
    rows = eligible[ids]
    result=[]
    for step,b in enumerate(range(100,1401,100)):
        assert np.isin(nn[step],ids[:b]).all()
        for c,y in labels.items():
            result.append(dict(bank=bank, radius=radius/100, method=f"pc_r{radius:03d}", condition=c, budget=b, seed=0,
                annotation_sha256=annotation[c][1], membership_key=source.membership(rows[:b],y[ids[:b]]),
                test_count=len(truth),one_nn=100*np.mean(y[nn[step]]==truth)))
    return pd.DataFrame(result)


def verify_pinned(scores, controls, method):
    keys = ["condition","budget","annotation_sha256","seed","membership_key","bank"]
    checked = scores.merge(controls[controls.method==method],on=keys,validate="one_to_one")
    assert len(checked)==len(scores)
    np.testing.assert_allclose(checked.one_nn_x,checked.one_nn_y,atol=1e-5,rtol=0)


def sweep(bank):
    local = CACHE/bank
    out = ROOT/bank
    (out/"orders").mkdir(parents=True,exist_ok=True)
    meta = source.metadata(bank)
    data = source.validated(bank)
    _,_,raw,eligible,*_ = data
    pin = json.loads((local/"pins.json").read_text())
    assert pin["graph_sha256"]==source.digest(local/"edge_thresholds.npz")
    assert pin["feature_sha256"]==meta["feature_sha256"] and pin["radii"]==RADII.tolist()
    edge = sparse.load_npz(local/"edge_thresholds.npz")
    c = source.CACHE/"calibration"/bank
    tags = json.loads((ROOT.parent/"balanced_coverage_20261211/calibration"/bank/"geometry.json").read_text())
    assert source.digest(c/"graph.npz")==tags["graph_sha256"]
    assert tags["eligible_sha256"]==meta["eligible_sha256"]
    cal = int(round(100*tags["radius"]))
    with np.load(c/"orders/pc_calibrated.npz") as src:
        expected = src["local"][:1400]
        np.testing.assert_array_equal(src["rows"][:1400],eligible[expected])
    refs = pd.read_csv(source.ARCHIVE/"accuracy.csv")
    refs = refs[refs.bank==bank]
    original = source.histories(bank,eligible)["probcover"]
    fixed = {65:raw,cal:sparse.load_npz(c/"graph.npz").tocsr()}
    if cal==65:
        assert (raw!=fixed[65]).nnz==0
    result=[]
    audit = dict(bank=bank, eligible_sha256=meta["eligible_sha256"], feature_sha256=meta["feature_sha256"],
                 calibration=cal/100, clean_test_tuned=True, arms={})
    for radius in dict.fromkeys([65,cal, *map(int,RADII)]):
        name = f"pc_r{radius:03d}"
        built = graph_at(edge,radius)
        g = fixed.get(radius,built)
        mismatches = int((g!=built).nnz) if radius in fixed else 0
        g.sort_indices()
        ids, remaining = greedy(g,symmetric=radius not in fixed)
        if radius == 65:
            np.testing.assert_array_equal(ids,original)
        if radius == cal:
            np.testing.assert_array_equal(ids,expected)
        rows = eligible[ids]
        np.savez(out/"orders"/(name+".npz"),local=ids,rows=rows)
        arm = dict(radius=radius/100, edges=int(g.nnz), count=len(ids),uncovered=remaining, archived=radius in fixed,
            boundary_edge_differences=mismatches, order_sha256=hashlib.sha256(rows.astype("<i8").tobytes()).hexdigest())
        audit["arms"][name]=arm
        if len(ids)==1400:
            frame=score(bank,radius,ids,data)
            if radius==65:
                verify_pinned(frame,refs,"probcover")
            if radius==cal:
                verify_pinned(frame,refs,"pc_calibrated")
            arm["clean_mean"] = float(frame.loc[frame.condition=="clean","one_nn"].mean())
            result.append(frame)
        print(bank,name,g.nnz,len(ids),arm.get("clean_mean","exhausted"),flush=True)
        (out/"order_audit.json").write_text(json.dumps(audit,indent=2)+"\n")
        del g,built
    scores = pd.concat(result, ignore_index=True)
    scores.to_csv(out/"accuracy.csv",index=False,float_format="%.6f")
    rank = scores[scores.condition=="clean"].groupby("radius").one_nn.mean().sort_values(ascending=False)
    print(bank,rank.round(3).to_dict(),flush=True)
    for r in rank.index[:3]:
        i = int(round(100*r))
        dest = local/f"pc_r{i:03d}"
        dest.mkdir(exist_ok=True)
        graph = fixed[i] if i in fixed else graph_at(edge,i)
        sparse.save_npz(dest/"graph.npz",graph,compressed=False)
        audit["arms"][dest.name]["graph_sha256"]=source.digest(dest/"graph.npz")
    (out/"order_audit.json").write_text(json.dumps(audit,indent=2)+"\n")


if __name__=="__main__":
    for b in sys.argv[1:]:
        sweep(b)
