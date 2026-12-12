"""Audit isolation and diversity after each fixed plain order was selected."""
import json
import numpy as np
import pandas as pd
from scipy import sparse

from geometry import ROOT, CACHE, source
from tables import BANKS, write


def counts(bank):
    _,_,graph,eligible,labels,*_=source.validated(bank)
    audits=json.loads((ROOT/bank/"order_audit.json").read_text())
    ranks=pd.read_csv(ROOT/"rankings.csv")
    winner=ranks[(ranks.bank==bank)&(ranks["rank"]==1)].method.item()
    for name in dict.fromkeys([winner,"pc_r065",f'pc_r{round(100*audits["calibration"]):03d}']):
        arm=audits["arms"][name]
        path=CACHE/bank/name/"graph.npz"
        if name=="pc_r065":
            g=graph
        elif path.exists():
            assert source.digest(path)==arm["graph_sha256"]
            g=sparse.load_npz(path)
        else:
            assert arm["radius"]==audits["calibration"]
            g=sparse.load_npz(source.CACHE/"calibration"/bank/"graph.npz")
        isolated=g.getnnz(axis=0)==1
        assert g.diagonal().all()
        with np.load(ROOT/bank/"orders"/(name+".npz")) as src:
            order=src["local"]
            np.testing.assert_array_equal(eligible[order],src["rows"])
        for b in range(100,1401,100):
            ids=order[:b]
            freq=np.bincount(labels["clean"][ids])
            yield dict(bank=bank, method=name, radius=arm["radius"], selected_on_clean_test=name==winner,
                budget=b, eligible=len(eligible), isolated_count=isolated.sum(),
                isolated_percent=100*isolated.mean(), selected_isolated=isolated[ids].sum(),
                classes_seen=np.count_nonzero(freq), effective_classes=b*b/(freq@freq),
                covered=(g[ids].getnnz(axis=0)>0).sum())


if __name__=="__main__":
    stats=pd.DataFrame(row for bank in BANKS for row in counts(bank))
    write(stats,"class_counts.csv")
    print(stats[stats.budget.isin([100,1400])].round(3).to_string(index=False))
