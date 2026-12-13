"""A weight should transfer to independently calibrated balls and the released adaptive selector."""
import hashlib
import json
from pathlib import Path
import sys

import numpy as np
from scipy import sparse

from ambiguity import product, extend
from tasks import HERE

LIB = HERE.parent
TUNED = (("radius_product_20261212","imagenet50","clean","cross_pc"),
         ("radius_product_20261212","byol","clean","cross_pc"),
         ("radius_product_20261212","byol","cifar100n","cross_pc"))
CAL = "calreg_pc"


def jobs():
    yield from TUNED
    for case in ("clean","cifar100n"):
        if case == "clean":
            yield "released","imagenet50",case,"cross_release"
        for bank in ("byol","simclr"):
            yield "calibrated",bank,case,CAL
        for bank in ("byol","simclr"):
            yield "released",bank,case,"cross_release"


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


class Calibrated(product.Product):
    def __init__(self,bank):
        super().__init__("cross_pc")
        self.bank=bank

    def ball_geometry(self,eligible,nn):
        path=LIB/"covherding_balanced_coverage_20261211"/self.bank
        meta=json.loads((path/"geometry.json").read_text())
        assert meta["radius"]==max(x["radius"] for x in meta["purity_curve"] if x["purity"]>=0.95)==.5
        assert digest(path/"graph.npz")==meta["graph_sha256"]
        ref=json.loads((HERE/self.bank/"evaluation_manifest.json").read_text())
        assert meta["eligible_sha256"]==ref["eligible_sha256"]
        graph=sparse.load_npz(path/"graph.npz").astype(bool).tocsr()
        assert graph.has_canonical_format and graph.diagonal().all() and graph.shape==(len(nn),len(nn))
        with np.load(path/"orders/pc_calibrated.npz") as h:
            ids=h["local"][:1400]
            np.testing.assert_array_equal(eligible[ids],h["rows"][:1400])
        cert=LIB/"prototype_maxherding_20261211/confirmation/2026121201"/self.bank/"manifest.json"
        assert hashlib.sha256(eligible[ids].astype("<i8").tobytes()).hexdigest()==json.loads(cert.read_text())["orders"]["pc_calibrated"]
        return ids[:100],np.stack(graph.nonzero()).astype(np.int64)

    def score(self,p,margin,ids,arm,votes=None):
        assert arm==CAL
        return super().score(p,margin,ids,"cross_pc",votes)


def link(src,dest):
    assert src.is_file() and src.stat().st_size > 0, src
    dest.parent.mkdir(exist_ok=True,parents=True)
    try:
        dest.symlink_to(src)
    except FileExistsError:
        assert dest.resolve()==src.resolve()


def run(index,scope="screen"):
    job=list(jobs())[index]
    group,bank,case,arm=job
    assert (HERE/"stress.txt").read_text().splitlines()[index].split()==list(job)
    if group=="radius_product_20261212":
        root=HERE/"tuned"
        link(LIB/group/"archive_native.csv",root/"archive_native.csv")
        link(HERE/bank/"evaluation_manifest.json",root/bank/"evaluation_manifest.json")
        extend(index,"stress",TUNED,root)
    elif group=="calibrated":
        assert digest(HERE/"run_regret.py")=="d358687a72da5228b1361fb7837fd55c749fabda6c4d96ceb97c371b3ee7f8ab"
        import run_regret as core
        core.ROOT,core.ARMS=HERE,(CAL,)
        core.run(bank,case,arm,scope,external=Calibrated(bank))
    else:
        assert group=="released"
        for f in ("cold.npz","certified.json"):
            link(LIB/"transfer_uncertainty_20261212/released"/bank/f,HERE/bank/f)
        from adaptive_weight import evaluate
        evaluate(bank,case,"exact_release" if bank!="imagenet50" else arm,scope)


if __name__=="__main__":
    if len(sys.argv)==1:
        for row in jobs():print(*row)
    else:run(int(sys.argv[1]))
