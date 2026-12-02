from pathlib import Path
import pandas as pd

HERE = Path(__file__).resolve().parent
OTHER = HERE.parent / "backup_consensus/replication"


def main():
    output=[]
    for seed in (20261221,20261222):
        data = pd.read_csv(HERE/f"pilot_{seed}.csv")
        control = pd.read_csv(OTHER/f"replicate_{seed}.csv")
        control = control[control.method.isin(["maxherding","bootstrap"])]
        assert (HERE/f"pilot_{seed}.json").read_bytes() == (OTHER/f"replicate_{seed}.json").read_bytes()
        total=pd.concat([data,control])
        assert len(total)==800 and total.pool_seed.eq(seed).all() and total.pool_sha256.nunique()==1
        assert total[total.budget.eq(100)].acquired_order_sha256.nunique()==1
        table=total.pivot(index=["condition","budget"],columns="method",values="one_nn")
        assert not table.isna().any().any()
        table=table[table.index.get_level_values("budget")>=400]
        conditions=table.index.get_level_values("condition")
        domains={"all":table,"clean":table.loc[["clean"]],"human":table.loc[["cifar100n"]],
                 "symmetric":table[conditions.str.startswith("sym")],"asymmetric":table[conditions.str.startswith("asym")]}
        for domain,d in domains.items():
            for cand in ("replacement","replacement_additive"):
                for ref in ("maxherding","bootstrap"):
                    delta=(d[cand]-d[ref]).round(5)
                    output.append(dict(seed=seed,domain=domain,candidate=cand,reference=ref,pairs=len(d),
                                       gain_pp=delta.mean(),wins=(delta>0).sum(),ties=(delta==0).sum()))
    results=pd.DataFrame(output)
    results.round(5).to_csv(HERE/"summary.csv",index=False)
    for label,g in results.groupby(["candidate","domain"]):
        if ((g.gain_pp>=.5)&(g.wins*2>g.pairs)).all():
            print("Advance:",label)
    print(results.groupby(["domain","candidate","reference"]).gain_pp.mean().round(2))


if __name__ == "__main__":
    main()
