"""Prespecified high-noise component and contextual comparisons on both folds."""
from pathlib import Path

import pandas as pd

HERE=Path(__file__).resolve().parent
STUDY=HERE.parents[1]
CANDIDATE="sqrt_vote_discount_support"
RAW="vote_discount_support"
PRIMARY=[RAW,"maxherding","uherding","bootstrap"]
CONTEXT=["uncovered_support","probcover"]
CASES=("clean","cifar100n","sym50","asym50")
KEY=["condition","replicate","seed","budget","annotation_sha256"]
FIVE=[400,800,1200,1600,2000]


def summaries():
    cells,summaries,decisions=[],[],[]
    for filename,metric in (("accuracy.csv","mlp"),("one_nn.csv","one_nn")):
        arms=pd.read_csv(HERE/filename)
        base=pd.read_csv(STUDY/"density/confirmation"/filename)
        base=base[base.method.isin(PRIMARY[1:])]
        h=pd.read_csv(STUDY/"support_confirmation"/filename).query("scope=='five'")
        pc=pd.read_csv(STUDY/"fresh_probcover"/filename).query("scope=='five'")
        allrows=pd.concat([arms,base,h,pc],ignore_index=True)
        wide=allrows[allrows.condition.isin(CASES)].pivot(index=KEY,columns="method",values=metric)
        if set(wide)!={CANDIDATE,*PRIMARY,*CONTEXT} or wide.shape!=(40,7) or wide.isna().any().any():
            raise ValueError("Mismatched fold, seed, vector, checkpoint, or method")
        tests={}
        for (rep,c),group in wide.groupby(level=["replicate","condition"]):
            if list(sorted(group.index.get_level_values("budget")))!=FIVE:
                raise ValueError("Incomplete curve")
            for ref in [*PRIMARY,*CONTEXT]:
                delta=(group[CANDIDATE]-group[ref]).round(8)
                wins=int(delta.gt(0).sum())
                tests[rep,c,ref]=bool(delta.mean()>=.5-1e-10 and wins>=4)
                summaries.append(dict(metric=metric,replicate=rep,condition=c,reference=ref,mean_pp=delta.mean(),
                                      wins=wins,ties=int(delta.eq(0).sum()),budgets=len(group),passes=tests[rep,c,ref]))
                for key,d in delta.items():
                    cells.append(dict(zip(KEY,key),method=CANDIDATE,reference=ref,metric=metric,candidate_accuracy=group.loc[key,CANDIDATE],
                                      reference_accuracy=group.loc[key,ref],delta_pp=d))
        for c in CASES:
            decisions.append(dict(metric=metric,condition=c,passes_primary_both_folds=all(tests[r,c,ref] for r in (1,2) for ref in PRIMARY),
                                  passes_H_both_folds=all(tests[r,c,CONTEXT[0]] for r in (1,2)),
                                  passes_ProbCover_both_folds=all(tests[r,c,CONTEXT[1]] for r in (1,2)),
                                  passes_both_contexts_on_both_folds=all(tests[r,c,ref] for r in (1,2) for ref in CONTEXT)))
    for name,rows in (("paired_cells",cells),("paired_summary",summaries),("decisions",decisions)):
        pd.DataFrame(rows).to_csv(HERE/f"{name}.csv",index=False,float_format="%.6f")
    print(pd.DataFrame(decisions).to_string(index=False))


if __name__=="__main__":
    summaries()
