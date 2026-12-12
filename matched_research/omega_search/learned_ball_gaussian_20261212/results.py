"""Verify all orders, summarize paired gains and apply the prespecified continuation gate."""
import hashlib
import json
from pathlib import Path
import sys

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent
sys.path.insert(0,str(ROOT.parent/"prototype_jackknife_20261212"))
from orders import CASES, DATA, checked_inputs

METHODS = ("learned_blend","half_blend")
REGIMES = {"Clean":["clean"],"Symmetric 20–50%":[f"sym{r}" for r in (20,30,40,50)],
           "Asymmetric 20–50%":[f"asym{r}" for r in (20,30,40,50)],"CIFAR-100N":["cifar100n"]}


def summarize():
    ids, cases = checked_inputs()
    pairs = pd.read_csv(ROOT/"paired.csv")
    accuracy = pd.read_csv(ROOT/"accuracy.csv")
    assert len(accuracy)==360 and accuracy.metric.eq("mlp").sum()==80
    assert len(pairs)==1620
    native_replay=pd.read_csv(ROOT/"clean_native_replay.csv")
    main_clean=accuracy.query("method=='learned_blend' and condition=='clean' and metric=='mlp' and budget>=800")
    native_keys=["condition","method","budget","annotation_sha256","metric","membership_key"]
    pd.testing.assert_frame_equal(native_replay[native_keys].reset_index(drop=True),
                                  main_clean[native_keys].sort_values("budget").reset_index(drop=True))
    np.testing.assert_allclose(native_replay.accuracy,main_clean.sort_values("budget").accuracy,atol=1e-6,rtol=0)
    independent=pd.read_csv(ROOT/"nearest_replay.csv")
    key=["condition","draw","method","budget"]
    first=accuracy[accuracy.metric.eq("one_nn")].sort_values(key).reset_index(drop=True)
    second=independent.sort_values(key).reset_index(drop=True)
    pd.testing.assert_frame_equal(first[key],second[key])
    np.testing.assert_allclose(first.accuracy,second.accuracy,atol=1e-6,rtol=0)
    assert not pairs.duplicated(["condition","draw","seed","method","reference","budget","metric"]).any()
    assert pairs.seed.eq(0).all() and pairs.test_count.eq(10000).all()
    orders = []
    traces = []
    base = np.load(DATA/"orders/maxherding.npy")
    kernel = np.load(DATA/"kernel.npy",mmap_mode="r")
    cutoff = np.float32(np.exp(-.65**2))
    fixed = None
    for case in CASES:
        draw, annotation, observed = cases[case]
        case_rows = accuracy[accuracy.condition.eq(case)]
        assert case_rows.draw.eq(draw).all() and case_rows.annotation_sha256.eq(annotation).all()
        for method in METHODS:
            with np.load(ROOT/"orders"/f"{case}_{method}.npz") as f:
                selected, rows, labels = f["local"],f["rows"],f["known"]
            np.testing.assert_array_equal(selected[:100],base[:100])
            np.testing.assert_array_equal(rows,ids[selected])
            np.testing.assert_array_equal(labels,observed[selected])
            assert len(selected)==len(np.unique(selected))==1400
            if method=="half_blend":
                if fixed is None:
                    fixed = selected
                np.testing.assert_array_equal(fixed,selected)
            else:
                logs = json.loads((ROOT/"traces"/f"{case}.json").read_text())
                assert len(logs)==13
                for hist, row in enumerate(logs,1):
                    n = hist*100
                    assert row["history"]==n and row["pair_count"]==n*(n-1)//2
                    x,y = np.triu_indices(n,1)
                    os = kernel[np.ix_(selected[:n],selected[:n])][x,y]>cutoff
                    eq = labels[:n][x]==labels[:n][y]
                    assert int(os.sum())==row["inside"] and int(eq.sum())==row["agreements"]
                    assert int(np.sum(os & eq))==row["agreements_inside"]
                traces.extend(logs)
            orders.append(dict(condition=case,method=method,draw=draw,annotation_sha256=annotation,
                selected_rows_sha256=hashlib.sha256(rows.astype("<i8").tobytes()).hexdigest(),
                final_in_common_with_max=len(np.intersect1d(selected,base))))
    pd.DataFrame(orders).to_csv(ROOT/"order_hashes.csv",index=False)
    trace = pd.DataFrame(traces)
    trace.to_csv(ROOT/"fit_history.csv",index=False,float_format="%.12g")
    records = []
    for regime, conditions in REGIMES.items():
        for (method,ref,metric), block in pairs[pairs.condition.isin(conditions)].groupby(["method","reference","metric"]):
            assert len(block)==len(conditions)*(4 if metric=="mlp" else 14)
            records.append(dict(regime=regime,method=method,reference=ref,metric=metric,comparisons=len(block),
                wins=int(block.delta_pp.gt(0).sum()),ties=int(block.delta_pp.eq(0).sum()),mean_pp=block.delta_pp.mean()))
    regs=pd.DataFrame(records)
    regs.to_csv(ROOT/"regimes.csv",index=False,float_format="%.6f")
    later_records = []
    for regime, cases_in_regime in REGIMES.items():
        later = pairs[pairs.condition.isin(cases_in_regime) & pairs.budget.gt(100)]
        for (method,ref,metric), cell_data in later.groupby(["method","reference","metric"]):
            later_records.append(dict(regime=regime,method=method,reference=ref,metric=metric,
                comparisons=len(cell_data), wins=int(cell_data.delta_pp.gt(0).sum()),
                ties=int(cell_data.delta_pp.eq(0).sum()),mean_pp=cell_data.delta_pp.mean()))
    later_stats=pd.DataFrame(later_records)
    later_stats.to_csv(ROOT/"after_common_start.csv",index=False,float_format="%.6f")
    stats=pd.read_csv(ROOT/"summary.csv")
    core = stats.query("method=='learned_blend' and reference=='best_three' and metric=='mlp'").copy().set_index("condition")
    matched = stats.query("method=='learned_blend' and reference=='half_blend' and metric=='mlp'").set_index("condition")
    core["core_effect"] = (core.wins>=3)&(core.mean_pp>=.5)
    core["mean_vs_fixed"] = matched.mean_pp
    passes=[]
    for regime,conditions in list(REGIMES.items())[:3]:
        block = core.loc[conditions]
        count = int(block.core_effect.sum())
        needed = 1 if regime=="Clean" else 3
        fixed_gain = float(block.mean_vs_fixed.mean())
        passed = count>=needed and fixed_gain>0
        passes.append(dict(regime=regime,qualifying=count,required=needed,mean_pp_vs_half=fixed_gain,advance=bool(passed)))
    (ROOT/"gate.json").write_text(json.dumps(passes,indent=2)+"\n")
    def cell(regime,method,ref,metric="mlp"):
        row=regs[(regs.regime==regime)&(regs.method==method)&(regs.reference==ref)&(regs.metric==metric)].iloc[0]
        return f"{row.wins}/{row.comparisons}, {row.mean_pp:+.2f}"
    lines=["# Learning the Gaussian and ball mixture on CIFAR-100 SimCLR","",
        "Both candidate arms began with the same first 100 ordinary MaxHerding images. The learned arm fitted nonnegative Gaussian and fixed-radius slopes to same-label agreement among all distinct labeled pairs, then used their relative size in greedy coverage. The other arm fixed the two slopes equal. Each completed its own 1,400-label trajectory. The fixed geometry-only arm shared its acquisition order across noise conditions. All observed labels trained the original 300-epoch classifier. The guards reproduced all 1,400 original MaxHerding picks, all 1,400 original ProbCover picks and the clean native first-100 accuracy.","",
        "Each cell gives strict wins / checkpoints and the paired mean difference in test accuracy, in percentage points. Best reference is the highest of MaxHerding, classifier U-Herding and fixed-radius ProbCover at each budget and noise setting. The native classifier was evaluated at 100, 400, 800 and 1,400 labels and raw cosine 1NN every 100 through 1,400.","",
        "| Setting | Learned vs Max, native | Learned vs best reference, native | Learned vs fixed half, native | Fixed half vs best reference, native | Learned vs best reference, 1NN |",
        "|---|---:|---:|---:|---:|---:|"]
    for regime in REGIMES:
        values=[cell(regime,"learned_blend","maxherding"),cell(regime,"learned_blend","best_three"),
                cell(regime,"learned_blend","half_blend"),cell(regime,"half_blend","best_three"),
                cell(regime,"learned_blend","best_three","one_nn")]
        lines.append("| "+" | ".join([regime,*values])+" |")
    first=trace[trace.history.eq(100)]
    last=trace[trace.history.eq(1300)]
    live=trace.ball_ratio.gt(0)
    passed=[r["regime"] for r in passes if r["advance"]]
    sym_later=later_stats.query("regime=='Symmetric 20–50%' and method=='learned_blend' and reference=='best_three' and metric=='mlp'").iloc[0]
    diagnostic=pd.read_csv(ROOT/"pair_prediction.csv")
    by_scope=diagnostic[diagnostic.scope.eq("inside_radius")].set_index("condition")
    assert len(by_scope)==10
    lines+= ["",f"Restricting the descriptive symmetric-noise comparison to the three budgets after the common MaxHerding start gives {sym_later.wins}/{sym_later.comparisons} strict native wins and {sym_later.mean_pp:+.2f} pp against the strongest reference. The promotion rule includes the 100-label budget.",
        "",f"On newly labeled images in each subsequent batch, the learned jump improved observed pair-agreement prediction over a Gaussian-only fit in {int(by_scope.learned_minus_gaussian.lt(0).sum())}/10 settings for pairs inside the radius. On clean data the in-radius Brier loss fell by {-by_scope.loc['clean','learned_minus_gaussian']:.3f}. These scores evaluate label agreement conditional on the selected sample. Classification accuracy is evaluated above."]
    lines += ["",f"At 100 labels all fits saw {first.inside.iat[0]:,} in-radius pairs among {first.pair_count.iat[0]:,} pairs. At 1,300 labels there were {last.inside.min():,}–{last.inside.max():,} in-radius pairs among {last.pair_count.iat[0]:,}. The fitted ball weight was positive in {int(live.sum())} of {len(trace)} acquisition rounds. The ten conditions share the same feature bank, the synthetic rates use a nested common random draw and all evaluations share the same clean test set.",
        "", ("The prespecified cross-bank gate passed for "+", ".join(passed)+".") if passed else "The prespecified gate for a second bank did not pass on clean labels or either synthetic family.",
        "", "[Learning rule](PROTOCOL.md) · [Closest prior work](prior.md) · [Independent real-data checks](real_formula_checks.csv) · [All paired budget results](paired.csv) · [Gains by family and reference](regimes.csv) · [Gains after the common start](after_common_start.csv) · [Paired 1NN test-image intervals](nearest_intervals.csv) · [Next-batch agreement](pair_prediction.csv) · [Pair support and weights by batch](fit_history.csv) · [Order checks](order_hashes.csv) · [Continuation gate](gate.json)"]
    (ROOT/"RESULTS.md").write_text("\n".join(lines)+"\n")
    print(regs.query("method=='learned_blend' and reference=='best_three'").to_string(index=False))
    print(json.dumps(passes,indent=2))


if __name__=="__main__":
    summarize()
