"""Check all original memberships and compute native paired differences."""
from pathlib import Path

import pandas as pd


HERE = Path(__file__).resolve().parent
REFERENCES = ["maxherding", "bootstrap", "uherding", "js", "risk_only"]
CANDIDATES = ["backup_plurality", "backup_consensus", "margin_bootstrap"]
CONDITIONS = ["clean","cifar100n",*[f"{k}{r}" for k in ("sym","asym") for r in (20,30,40,50)]]


def validated_data():
    source = pd.read_csv(HERE.parent / "results/accuracy.csv")
    data = pd.concat([source[source.method.isin(REFERENCES)],
                      pd.read_csv(HERE / "accuracy.csv"),
                      pd.read_csv(HERE / "margin_accuracy.csv")], ignore_index=True)
    design = pd.MultiIndex.from_product([CONDITIONS, range(100,2001,100), REFERENCES + CANDIDATES],
                                        names=["condition","budget","method"])
    data = data.set_index(design.names).reindex(design).reset_index()
    assert data[["seed","mlp","one_nn","membership_key","annotation_sha256"]].notna().all().all()
    assert data.seed.eq(0).all() and data.groupby("condition").annotation_sha256.nunique().eq(1).all()
    warm = data[data.budget.eq(100)].groupby("condition")
    assert warm[["membership_key","one_nn"]].nunique().eq(1).all().all()
    print("Identical-history neural refit maximum spread (pp)", (warm.mlp.max()-warm.mlp.min()).max())
    return data


def main():
    data = validated_data()
    rows = []
    interactions = []
    domains = dict(all=CONDITIONS, symmetric=CONDITIONS[2:6], asymmetric=CONDITIONS[6:],
                   **{c:[c] for c in CONDITIONS})
    for metric in ("mlp","one_nn"):
        frame = data[data.budget.ge(400)].pivot(index=["condition","budget"],columns="method",values=metric)
        for domain, cond in domains.items():
            d = frame.loc[cond]
            interaction = (d.margin_bootstrap-d.uherding)-(d.bootstrap-d.maxherding)
            interactions.append(dict(domain=domain,metric=metric,pairs=len(d),interaction_pp=interaction.mean()))
            for cand in CANDIDATES:
                refs = REFERENCES + (["backup_plurality"] if cand=="backup_consensus" else [])
                for ref in refs:
                    delta = (d[cand]-d[ref]).round(6)
                    rows.append(dict(domain=domain,metric=metric,candidate=cand,reference=ref,
                                     pairs=len(delta),gain_pp=delta.mean(),wins=(delta>0).sum(),ties=(delta==0).sum()))
    tab = pd.DataFrame(rows)
    tab.round(5).to_csv(HERE/"summary.csv",index=False)
    pd.DataFrame(interactions).round(5).to_csv(HERE/"interaction.csv",index=False)
    for name,r in tab.query("metric=='mlp' and reference in ['maxherding','bootstrap','uherding'] and domain in ['all','clean','symmetric','asymmetric','cifar100n']").groupby(["candidate","domain"]):
        if ((r.gain_pp >= .5) & (r.wins*2 > r.pairs)).all():
            print("Qualifies for independent confirmation",name)
    print(tab.query("domain=='all' and metric=='mlp'").round(3).to_string(index=False))


if __name__ == "__main__":
    main()
