"""Native MLP and raw-feature 1NN comparisons for the consensus-target pilot."""
import argparse
import csv
import numpy as np
import evaluation as base
from select_targets import ROOT, BASE, ARCHIVE, ARM

base.CAMPAIGN = ROOT
REFERENCES = ("maxherding","probcover","uherding","pc_calibrated")
base.ARMS = (ARM,)
base.CONDITIONS = ("clean", "sym20", "sym30", "sym40", "sym50")


def read(path):
    with path.open() as f:
        return list(csv.DictReader(f))


def export(bank):
    destination = ROOT/bank
    selected = np.load(destination/"orders"/(ARM+".npz"))["rows"]
    pc = read(BASE/bank/"accuracy.csv")
    rows, paired = [], []
    for c,m in base.tasks(bank):
        reference = [row for method in REFERENCES[:-1] for row in
                     read(ARCHIVE[bank]/"trajectories"/f"{c}_{method}"/"accuracy.csv")]
        refs = {(a["method"],int(a["budget"])):a for a in reference+pc if a["condition"]==c}
        with np.load(destination/"evaluation/orders"/c/(m+".npz")) as data:
            np.testing.assert_array_equal(data["rows"],selected)
            y = data["known"]
        group = read(destination/"evaluation/trajectories"/f"{c}_{m}"/"accuracy.csv")
        assert [int(r["budget"]) for r in group] == list(base.BUDGETS)
        for b,r in zip(base.BUDGETS,group):
            assert (m,c,str(0),base.worker.study.membership_key(selected[:b],y[:b])) == (r["method"],r["condition"],r["seed"],r["membership_key"])
            for target in REFERENCES:
                a = refs[target,b]
                assert (r["annotation_sha256"],r["seed"]) == (a["annotation_sha256"],a["seed"])
                paired.append(dict(bank=bank,condition=c,budget=b,seed=0,method=m,reference=target,
                    mlp=float(r["mlp"]), reference_mlp=float(a["mlp"]), mlp_delta=float(r["mlp"])-float(a["mlp"]),
                    one_nn=float(r["one_nn"]), reference_one_nn=float(a["one_nn"]), one_nn_delta=float(r["one_nn"])-float(a["one_nn"])))
            rows.append(dict(bank=bank,**r))
    base.save_csv(destination/"accuracy.csv",rows)
    base.save_csv(destination/"paired.csv",paired)
    ceiling, summary = promotion_gate(bank, paired)
    base.save_csv(destination/"budget_ceiling.csv",ceiling)
    base.save_csv(destination/"gate.csv",summary)


def promotion_gate(bank, paired):
    ceiling, summary = [], []
    for c,_ in base.tasks(bank):
        group = []
        for b in base.BUDGETS:
            cell = [r for r in paired if r["condition"] == c and r["budget"] == b]
            assert len(cell) == 4 and {r["reference"] for r in cell} == set(REFERENCES)
            strongest = min(cell, key=lambda r:r["mlp_delta"])
            row = dict(bank=bank,condition=c,budget=b,seed=0,mlp=strongest["mlp"],
                       best_reference=strongest["reference"],best_reference_mlp=strongest["reference_mlp"],
                       min_mlp_gain=strongest["mlp_delta"],min_one_nn_gain=min(r["one_nn_delta"] for r in cell))
            ceiling.append(row)
            group.append(row["min_mlp_gain"])
        wins = sum(g > 1.e-9 for g in group)
        gain = float(np.mean(group))
        summary.append(dict(bank=bank,condition=c,strict_wins=wins,budgets=len(group),mean_min_mlp_gain=gain,
                            pass_condition=wins >= 3 and gain >= .5 - 1.e-9))
    passes = {r["condition"]:r["pass_condition"] for r in summary}
    sym_passes = sum(passes[c] for c in ("sym20","sym30","sym40","sym50"))
    for r in summary:
        r.update(clean_pass=passes["clean"],symmetric_rates_passed=sym_passes,
                 promote_bank=passes["clean"] or sym_passes >= 3)
    return ceiling, summary


if __name__=="__main__":
    cli=argparse.ArgumentParser()
    cli.add_argument("bank",choices=ARCHIVE)
    cli.add_argument("action",choices=("prepare","fit","collect"))
    cli.add_argument("index",type=int,nargs="?")
    a=cli.parse_args()
    if a.action=="prepare": base.prepare(a.bank)
    elif a.action=="fit": base.fit(a.bank,a.index)
    else: export(a.bank)
