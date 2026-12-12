"""Identify where existing prototype predictions improve on original graph diffusion."""
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent
STUDIES = ROOT.parent
KEY = ["bank","condition","seed","budget","annotation_sha256","membership_key","test_count"]


def run():
    parts = []
    for bank in ("byol","simclr","imagenet50"):
        for family, proto, graph in [
                ("symmetric", "prototype_maxherding_20261211", "prototype_diffusion_control_20261211"),
                ("asymmetric", "prototype_asymmetric_20261211", "prototype_asymmetric_20261211/diffusion")]:
            p = pd.read_csv(STUDIES/proto/bank/"accuracy.csv")
            p = p[p["sample"].eq("official_test")]
            g = pd.read_csv(STUDIES/graph/bank/"accuracy.csv")
            g = g[g.draw.eq(0)]
            keys = p.condition.str.startswith("asym" if family=="asymmetric" else "sym")
            if family=="symmetric":
                keys |= p.condition.isin(["clean","cifar100n"])
            a = p[keys].merge(g[KEY+["accuracy"]], on=KEY, validate="one_to_one", how="left")
            assert not a.accuracy.isna().any()
            a["regime"] = np.where(a.condition.str.startswith(("sym","asym")), family,a.condition)
            for head in ("local","global"):
                parts.append(a[KEY+["regime"]].assign(head=head, gain=(a[head+"_overall"]-a.accuracy).round(6)))
    data = pd.concat(parts,ignore_index=True)
    assert not data.duplicated(KEY+["head"]).any()
    summary = data.groupby(["bank","regime","head"]).gain.agg(comparisons="size", wins=lambda x:x.gt(0).sum(),
                                                             mean_pp="mean").reset_index()
    summary.to_csv(ROOT/"archive_headroom.csv",index=False,float_format="%.6f")
    return summary


if __name__ == "__main__":
    print(run().to_string(index=False))
