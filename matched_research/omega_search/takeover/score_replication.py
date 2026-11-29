"""Check every matched cell and report the prespecified symmetric-domain outcome."""
from pathlib import Path
import json

import pandas as pd

ROOT = Path(__file__).resolve().parent
SEEDS=(20261209,20261210)
CONDITIONS = ("clean","sym20","sym30","sym40","sym50","asym20","asym30","asym40","asym50","cifar100n")
BUDGETS = (400,800,1200,1600,2000)
REFS = ("maxherding","bootstrap","risk_only","takeover_uniform")


def paired():
    rows=[]
    annotations=set()
    for seed in SEEDS:
        filename=ROOT / f"replicate_{seed}.csv"
        df=pd.read_csv(filename)
        if set(df.pool_seed)!={seed} or df.pool_sha256.nunique()!=1:
            raise ValueError("Mixed candidate pools")
        if df[df.budget==100].acquired_order_sha256.nunique()!=1:
            raise ValueError("Different first acquisitions")
        if set(df.method)!=set((*REFS,"takeover")) or set(df.condition)!=set(CONDITIONS):
            raise ValueError("Wrong set of methods or conditions")
        for fixed_history in ("maxherding","takeover_uniform"):
            if not df[df.method==fixed_history].groupby("budget").acquired_order_sha256.nunique().eq(1).all():
                raise ValueError(f"Acquisition depends on labels in {fixed_history}")
        metadata=json.loads(filename.with_suffix(".json").read_text())
        if set(metadata)!=(set(CONDITIONS)-{"clean","cifar100n"}):
            raise ValueError("Missing synthetic noise condition")
        for record in metadata.values():
            sha=record["label_sha256"]
            if sha in annotations:
                raise ValueError("Synthetic noise draw repeated")
            annotations.add(sha)
        rows.append(df)
    pairs=pd.concat(rows).pivot(index=["pool_seed","condition","budget"],columns="method",values="one_nn").reset_index()
    if len(pairs)!=400 or pairs.isna().any().any():
        raise ValueError("Incomplete comparisons")
    pairs["domain"]=pairs.condition.str.replace(r"^(sym|asym)\d+$",r"\1",regex=True)
    for ref in REFS:
        pairs["vs_"+ref]=pairs.takeover-pairs[ref]
    return pairs


if __name__ == "__main__":
    selected=paired().query("budget in @BUDGETS")
    for keys in (["domain"],["domain","pool_seed"],["condition"],["domain","budget"]):
        for key,r in selected.groupby(keys):
            print(key,len(r),end="")
            for ref in REFS:
                d=r["vs_"+ref]
                print(f" | {ref}: {d.mean():+.3f} ({(d>1e-8).sum()})",end="")
            print()
