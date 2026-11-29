"""Paired comparison of error rankings on all cells and exact-release-supported cells."""
from pathlib import Path
import pandas as pd
import numpy as np

HERE = Path(__file__).resolve().parent
METRICS = ("auroc", "accuracy90", "accuracy80")


def summary(rows):
    keys = ["condition","budget"]
    if "pool_seed" in rows:
        keys.insert(0,"pool_seed")
    acc = rows.groupby(keys).one_nn.nunique()
    assert acc.eq(1).all() and rows.test_count.eq(10000).all()
    data = rows.pivot(index=keys,columns="score",values=list(METRICS))
    assert data.loc[:,(slice(None), ["geom","bootstrap","knn10"])].notna().all().all()
    records = []
    for metric in METRICS:
        for comp in ("bootstrap","knn10","trust"):
            for subset in ("all","release_valid"):
                p = data[metric]
                if subset=="release_valid":
                    p=p.dropna(subset=["trust"])
                p=p.dropna(subset=[comp]).reset_index()
                p["domain"]=p.condition.str.replace(r"^(sym|asym)\d+$",r"\1",regex=True)
                for domain,grp in p.groupby("domain"):
                    d=grp.geom-grp[comp]
                    records.append(dict(domain=domain, metric=metric, reference=comp,subset=subset,
                                        n=len(d),geom=grp.geom.mean(),control=grp[comp].mean(),diff=d.mean(),
                                        wins=int((d>1e-8).sum())))
    return pd.DataFrame(records)


def archived():
    rows=pd.concat([pd.read_csv(p) for p in HERE.glob("archived_*.csv")])
    reference=pd.read_csv(HERE.parent/"weights"/"diagnostic.csv")
    release=pd.read_csv(HERE.parent/"weights"/"trust_release.csv")
    boot=rows[rows.score=="bootstrap"].merge(reference[reference.score=="bootstrap"],on=["condition","budget"])
    assert len(boot)==40 and np.max(np.abs(boot.one_nn-boot["1nn_accuracy_percent"])) < 1e-9
    np.testing.assert_allclose(boot.auroc,boot.error_auroc,atol=2e-5)
    trust=rows[rows.score=="trust"].merge(release,on=["condition","budget"])
    assert len(trust)==len(release)
    np.testing.assert_allclose(trust.auroc,trust.published_auroc,atol=1e-6)
    return rows


if __name__ == "__main__":
    print(summary(archived()).query("subset=='release_valid'").round(4).to_string(index=False))
