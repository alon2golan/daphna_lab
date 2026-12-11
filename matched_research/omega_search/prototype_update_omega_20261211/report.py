"""Pair both acquisitions to the paper controls by budget, seed and annotation hash."""
from pathlib import Path
import pandas as pd

ROOT = Path(__file__).resolve().parent
KEY = ["condition","budget","seed","annotation_sha256"]


def report():
    archive = pd.read_csv(ROOT.parent/"adaptive_coverage/split_20261208/exports/imagenet50/accuracy.csv")
    paper = pd.read_csv(ROOT.parent/"prototype_paper_controls_20261211/accuracy.csv")
    paper = paper[paper.bank.eq("imagenet50")]
    summaries, details = [], []
    for c in ("clean","sym20","sym30","sym40","sym50"):
        files = [ROOT/"trajectories"/(c+"_"+m)/"accuracy.csv" for m in ("expected_change","class_count")]
        if not all(f.is_file() for f in files):
            continue
        candidate, count = [pd.read_csv(f).set_index(KEY) for f in files]
        if len(candidate) != 4 or len(count) != 4:
            continue
        assert candidate.index.equals(count.index)
        assert list(candidate.index.get_level_values("budget")) == [200,400,800,1400]
        for head in ("mlp", "one_nn"):
            controls = archive[archive.method.isin(["maxherding","uherding","probcover","npc","weighted_npc"])]
            table = controls.pivot(index=KEY,columns="method",values=head).reindex(candidate.index)
            assert table.notna().all().all()
            if head == "mlp":
                for m in ("pc_calibrated","typiclust","released_uherding"):
                    table[m] = paper[paper.method.eq(m)].set_index(KEY)[head].reindex(table.index)
            table["strongest"] = table.max(axis=1)
            table["count_only"] = count[head]
            for ref in table.columns:
                result = pd.concat([candidate[head].rename("accuracy"),table[ref].rename("reference_accuracy")],axis=1).dropna()
                delta = (result.accuracy-result.reference_accuracy).round(6)
                if result.empty:
                    continue
                details.append(result.assign(head=head,reference=ref,delta_pp=delta).reset_index())
                summaries.append(dict(condition=c,head=head,reference=ref,budgets=len(delta),wins=int(delta.gt(0).sum()),
                                      ties=int(delta.eq(0).sum()),mean_pp=delta.mean()))
    if details:
        pd.concat(details).to_csv(ROOT/"paired.csv",index=False,float_format="%.6f")
        pd.DataFrame(summaries).to_csv(ROOT/"summary.csv",index=False,float_format="%.6f")


if __name__ == "__main__":
    report()
