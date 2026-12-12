"""Keep the archived Barlow graph and apply the same purity rule to MoCo."""
import importlib.util
import json
import sys

import numpy as np
from scipy import sparse

from readouts import HERE, P, archive

REFERENCE=P/"covherding_balanced_coverage_20261211"


def load(t,name,pin):
    p=REFERENCE/(name+".py")
    assert t.sha(p)==pin
    spec=importlib.util.spec_from_file_location("original_"+name,p)
    module=importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def main(bank):
    t,_,src,_,eligible,_,_,_=archive(bank)
    out=HERE/bank
    if bank=="barlow":
        folder=REFERENCE/bank
    else:
        geo=load(t,"geometry","d9956ac65417a784f8fd72c1ab57b4a5fe3670fc99bbe6d184737e1fa4e0fd57")
        geo.CAMP=HERE/"purity"
        folder=geo.CAMP/bank
        if not (folder/"geometry.json").exists():
            geo.run(bank,"cpu")
    audit=t.read(folder/"geometry.json")
    assert audit["radius"]==max(r["radius"] for r in audit["purity_curve"] if r["purity"]>=.95)
    assert audit["eligible_sha256"]==t.sha(src/"inputs/eligible.npy")
    assert audit["feature_sha256"]==t.read(src/"inputs/provenance.json")["sha256"]["train.features"]
    assert audit["graph_sha256"]==t.sha(folder/"graph.npz")
    graph=sparse.load_npz(folder/"graph.npz").tocsr()
    assert graph.has_canonical_format and graph.diagonal().all() and graph.data.all()
    edges=np.stack(graph.nonzero())
    orig=load(t,"select_order","5267ef4da7640ff06abcbd4e7411ed8121ed1ec9a0607c505bd7c80d4ead0e06")
    pc,published,_=orig.selectors()
    ids=np.empty(0,int)
    for b in range(100,2001,100):
        batch=pc.query(published,None,edges,ids,np.ones(len(eligible)))
        ids=np.r_[ids,batch]
        assert len(np.unique(ids))==len(ids)==b
    if bank=="barlow":
        with np.load(folder/"orders/pc_calibrated.npz") as saved:
            np.testing.assert_array_equal(ids[:1400],saved["local"])
            np.testing.assert_array_equal(eligible[ids[:1400]],saved["rows"])
        audit["archived_picks_reproduced"]=1400
    if audit["radius"]==.65:
        with np.load(src/"orders/geometry/probcover.npz") as saved:
            np.testing.assert_array_equal(ids,saved["local"])
    pc.save_npz(out/"pc_calibrated.npz",local=ids,rows=eligible[ids])
    audit["order_sha256"]=t.sha(out/"pc_calibrated.npz")
    (out/"calibration.json").write_text(json.dumps(audit,indent=2)+"\n")
    print(bank,audit["radius"],audit["realized_purity"],len(ids),flush=True)


if __name__=="__main__":
    main(sys.argv[1])
