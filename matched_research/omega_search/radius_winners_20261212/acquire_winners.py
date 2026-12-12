"""Reuse the radius chosen with plain ProbCover, without retuning either weight."""
from pathlib import Path
import hashlib
import json
import sys

import numpy as np
import pandas as pd
from scipy import sparse

ROOT = Path(__file__).resolve().parent
SCREEN = ROOT.parent/"radius_screen_20261212"
sys.path.insert(0,str(ROOT.parent/"matched_radius_20261212"))
import acquire_radii as study
import bank as source

METHODS=("unit_tuned","shared_tuned","delegate_tuned")
ARCHIVED={"unit_tuned":"unit","shared_tuned":"shared_pc","delegate_tuned":"delegate_pc"}


def digest(rows):
    return hashlib.sha256(rows.astype("<i8").tobytes()).hexdigest()


def inputs(bank):
    values = source.validated(bank)
    train, near, raw, eligible, *_ = values
    table=pd.read_csv(SCREEN/"rankings.csv")
    winner=table[(table.bank==bank)&(table["rank"]==1)]
    assert len(winner)==1
    radius=winner.radius.item()
    name=winner.method.item()
    audit=json.loads((SCREEN/bank/"order_audit.json").read_text())
    original=json.loads((source.SHARED/bank/"order_audit.json").read_text())
    edge=source.CACHE/SCREEN.name/bank/name/"graph.npz"
    assert source.digest(edge)==audit["arms"][name]["graph_sha256"]
    graph=sparse.load_npz(edge).astype(bool).tocsr()
    assert graph.has_canonical_format and graph.diagonal().all()
    assert original["eligible_sha256"]==audit["eligible_sha256"]
    if bank=="simclr":
        assert radius==.65 and (graph!=raw).nnz==0
    with np.load(SCREEN/bank/"orders"/(name+".npz")) as h:
        plain=h["local"]
        np.testing.assert_array_equal(h["rows"],eligible[plain])
    assert len(np.unique(plain))==len(plain)==1400
    assert digest(eligible[plain])==audit["arms"][name]["order_sha256"]
    meta=dict(graph_sha256=source.digest(edge),feature_sha256=original["feature_sha256"],
              eligible_sha256=original["eligible_sha256"],neighbors_sha256=original["neighbors_sha256"],
              isolated=int((graph.getnnz(axis=0)==1).sum()),clean_test_tuned=True)
    return values,graph,plain,radius,meta


def archived_simclr(eligible,plain,radius,meta):
    bank="simclr"
    out=ROOT/bank
    (out/"orders").mkdir(parents=True,exist_ok=True)
    audit=dict(**meta,bank=bank,radius=radius,arms={})
    for name,previous in ARCHIVED.items():
        old=(source.HERE if previous=="delegate_pc" else source.SHARED)/bank
        receipt=json.loads((old/"order_audit.json").read_text())["arms"][previous]
        with np.load(old/"orders"/(previous+".npz")) as h:
            local=h["local"]
            np.testing.assert_array_equal(h["rows"],eligible[local])
        np.testing.assert_array_equal(local[:100],plain[:100])
        if name=="unit_tuned":
            np.testing.assert_array_equal(local,plain)
        assert digest(eligible[local])==receipt["order_sha256"]
        np.savez_compressed(out/"orders"/(name+".npz"),local=local,rows=eligible[local])
        audit["arms"][name]=dict(reused=previous,order_sha256=receipt["order_sha256"],unit_replay=1400)
    (out/"order_audit.json").write_text(json.dumps(audit,indent=2)+"\n")


if __name__=="__main__":
    for bank in sys.argv[1:]:
        data,graph,baseline,radius,meta=inputs(bank)
        if bank=="simclr":
            archived_simclr(data[3],baseline,radius,meta)
        else:
            study.order(bank,graph,data[1],data[3],baseline,radius,meta,ROOT,METHODS)
