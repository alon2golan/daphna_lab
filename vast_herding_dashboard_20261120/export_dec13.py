"""Join only measurements on the same bank, labels, seed and budget."""
from pathlib import Path
import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent / "matched_research/omega_search"
KEY = ["bank","condition","budget","seed","annotation_sha256"]
STUDIES = {"cross_pc":"co_coverage","joint_pc":"coverage_margin","regret_pc":"prototype_regret"}


def export():
    base = pd.read_csv(ROOT/"graph_variance_weight_20261211/accuracy.csv")
    def subset(d,m):
        return d.loc[d.method.eq(m),KEY+["mlp","one_nn"]].set_index(KEY)
    maxh = subset(base,"maxherding")
    assert len(maxh)==406 and (maxh.index.get_level_values("seed")==0).all()
    npc = subset(base,"npc_original")
    npc["one_nn"] = subset(base,"npc_all_labels").one_nn
    raw = pd.read_csv(ROOT/"npc_two_masks_20261211/accuracy.csv").assign(bank="byol").rename(
        columns={"released_linear":"mlp","one_nn_all":"one_nn"})
    old = subset(raw,"npc")
    np.testing.assert_allclose(old,npc.loc[old.index],rtol=0,atol=1e-5)
    methods = {m:subset(pd.read_csv(ROOT/(folder+"_20261212")/"accuracy.csv"),m)
               for m,folder in STUDIES.items()}
    transfer=ROOT/"transfer_weight_20261213/accuracy.csv"
    if transfer.exists():
        fresh=pd.read_csv(transfer)
        for m in STUDIES:
            addition=subset(fresh,m)
            old=methods[m]
            shared=addition.index.intersection(old.index)
            for col in ("mlp","one_nn"):
                a=addition.loc[shared,col]
                b=old.loc[shared,col]
                mask=a.notna()&b.notna()
                np.testing.assert_allclose(a[mask],b[mask],rtol=0,atol=1.e-5)
            methods[m]=addition.combine_first(old)
    methods.update(two_masks=subset(raw,"two_masks"),maxherding=maxh,
                   probcover=subset(base,"probcover"),uherding=subset(base,"uherding"),
                   released_uherding=subset(base,"released_uherding"),npc=npc)
    tuned = pd.read_csv(ROOT/"radius_product_20261212/accuracy.csv")
    unit = pd.read_csv(ROOT/"radius_winners_20261212/plain_mlp.csv")
    extend=ROOT/"transfer_weight_20261213/radius_pairs.csv"
    if extend.exists():
        scores=pd.read_csv(extend)
        extra=scores[scores.origin.eq("Test-tuned")].set_index(KEY)
        tuned=tuned.set_index(KEY+["method"])
        ix=tuned.xs("cross_pc",level="method").index
        updated=extra.accuracy.reindex(ix)
        where=tuned.index.get_level_values("method")=="cross_pc"
        tuned.loc[where,"mlp"]=updated.combine_first(tuned.loc[where,"mlp"].droplevel("method")).reindex(ix).values
        tuned=tuned.reset_index()
    frames=[]
    for mode in ("original","exploratory"):
        series = methods.copy()
        if mode=="exploratory":
            series.update({m:subset(tuned,m) for m in STUDIES})
            series["probcover"]=subset(unit,"unit_tuned")
        for m,d in series.items():
            assert d.index.isin(maxh.index).all()
            if m in STUDIES or m=="two_masks":
                start=d[d.index.get_level_values("budget")==100]
                parent=series["npc" if m=="two_masks" else "probcover"].loc[start.index]
                np.testing.assert_allclose(start,parent,atol=1e-5,rtol=0)
            frames.append(d.reset_index().assign(method=m,mode=mode))
    result=pd.concat(frames,ignore_index=True)
    assert not result.duplicated(["mode","method","bank","condition","budget"]).any()
    assert result.one_nn.between(0,100).all() and result.mlp.dropna().between(0,100).all()
    result.to_csv(HERE/"dec13_scores.csv",index=False,float_format="%.6f")


if __name__=="__main__":
    export()
