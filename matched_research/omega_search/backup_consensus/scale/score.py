"""Compare priorities with and without equal total bonus."""
from pathlib import Path
import pandas as pd


HERE = Path(__file__).resolve().parent
PAIRS = [
    ("bootstrap_small","bootstrap"),
    ("backup_consensus","bootstrap_small"),
    ("consensus_restored","bootstrap"),
    ("consensus_restored","backup_consensus"),
    ("bootstrap_small","maxherding"),
    ("consensus_restored","maxherding"),
]


def main():
    out=[]
    for seed in (20261221,20261222):
        raw=pd.read_csv(HERE/f"pilot_{seed}.csv")
        old=pd.read_csv(HERE.parent/"replication"/f"replicate_{seed}.csv")
        data=pd.concat([raw,old])
        assert (HERE/f"pilot_{seed}.json").read_bytes()==(HERE.parent/"replication"/f"replicate_{seed}.json").read_bytes()
        assert len(data)==1200 and data.pool_sha256.nunique()==1 and data.pool_seed.eq(seed).all()
        assert data[data.budget.eq(100)].acquired_order_sha256.nunique()==1
        table=data.query("budget>=400").pivot(index=["condition","budget"],columns="method",values="one_nn")
        assert not table.isna().any().any()
        conditions=table.index.get_level_values("condition")
        domains={"all":table,"clean":table.loc[["clean"]],"human":table.loc[["cifar100n"]],
                 "symmetric":table[conditions.str.startswith("sym")],"asymmetric":table[conditions.str.startswith("asym")]}
        for domain,d in domains.items():
            for cand,ref in PAIRS:
                diff=(d[cand]-d[ref]).round(5)
                out.append(dict(seed=seed,domain=domain,candidate=cand,reference=ref,pairs=len(d),
                                gain_pp=diff.mean(),wins=(diff>0).sum(),ties=(diff==0).sum()))
    results=pd.DataFrame(out)
    results.round(5).to_csv(HERE/"summary.csv",index=False)
    for label,g in results[results.reference.isin(["maxherding","bootstrap"])].groupby(["candidate","domain"]):
        if len(g)==4 and ((g.gain_pp>=.5)&(g.wins*2>g.pairs)).all():
            print("Advance",label)
    print(results.groupby(["domain","candidate","reference"]).gain_pp.mean().round(3))


if __name__ == "__main__":
    main()
