"""Audit that each fork uses the original published-method control and a shared prefix."""
from pathlib import Path
import pandas as pd


HERE=Path(__file__).resolve().parent


def main():
    forks=pd.read_csv(HERE/"pairs.csv")
    refs=pd.read_csv(HERE.parent/"results/accuracy.csv").query("method=='uherding'")
    pairs=forks.merge(refs,on=["condition","seed","budget","annotation_sha256"],validate="one_to_one")
    assert len(forks)==len(pairs)==40 and pairs.groupby("condition").budget.apply(lambda b: sorted(b)==[400,800,1200,2000]).all()
    assert pairs.native_reference_key.eq(pairs.membership_key).all()
    assert pairs.u_mlp.sub(pairs.mlp).abs().max()<1e-8 and pairs.u_1nn.sub(pairs.one_nn).abs().max()<1e-8
    for metric in ("mlp","1nn"):
        pairs[metric+"_gain"]=(pairs["candidate_"+metric]-pairs["u_"+metric]).round(5)
    domains={"all":pairs,"clean":pairs[pairs.condition=="clean"],"human":pairs[pairs.condition=="cifar100n"],
             "symmetric":pairs[pairs.condition.str.startswith("sym")],"asymmetric":pairs[pairs.condition.str.startswith("asym")]}
    rows=[]
    for name,x in domains.items():
        for metric in ("mlp","1nn"):
            gain=x[metric+"_gain"]
            rows.append(dict(domain=name,metric=metric,n=len(x),mean_pp=gain.mean(),wins=(gain>0).sum(),ties=(gain==0).sum(),
                             avg_batch_overlap=x.batch_overlap.mean()))
            if metric=="mlp" and pairs.mlp_gain.mean()>0 and gain.mean()>=.20 and (gain>0).mean()>.5:
                print("Advance full-trajectory domain:",name)
    summary=pd.DataFrame(rows).round(5)
    summary.to_csv(HERE/"summary.csv",index=False)
    print(summary.to_string(index=False))


if __name__=="__main__":
    main()
