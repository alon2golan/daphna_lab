"""Replace only U-Herding's weight in the last batch of recorded U-Herding histories."""
import argparse
import csv
from pathlib import Path
import numpy as np

import native
from native import worker
from snapshot_io import use_copied_inputs

ROOT=native.PROJECTS/"cifar100_conditional_margin_20261202"
BUDGETS=(400,800,1200,2000)


def original(condition):
    if condition in ("asym40","sym40"):
        return native.GRID
    if condition=="cifar100n":
        return native.HUMAN.parent/"herding/reference"
    return native.STOCK


def run(i):
    use_copied_inputs(worker.evaluate.inputs)
    plan=worker.checked_plan(ROOT)
    task=plan["tasks"][i]
    c=task["condition"]
    arrays,eligible,cfg=worker.load_data(ROOT,plan)
    features=np.asarray(arrays["train.features"][eligible])
    normalized=worker.a.unit_features(features)
    matrix=worker.similarity(plan)
    ref=original(c)/"trajectories"/f"{c}_uherding"
    prior=worker.source.read(ROOT/"inputs/prior_fits.json")
    weight_function=worker.study.margin_weights
    measurements=[]
    for budget in BUDGETS:
        with np.load(ref/f"query_{budget//100:02d}.npz") as record:
            history=record["previous_local_rows"]
            original_batch=record["local_indices"]
            original_weights=record["weights"]
            temp=record["temperature"].item()
        obs=plan["noises"][c]
        provider=worker.AcquiredOracle(obs["observed_path"],eligible,obs["observed_sha256"])
        known=provider.query(eligible[history])
        ref_rows=eligible[np.r_[history,original_batch]]
        baseline=worker.source.read(ref/f"budget_{budget:04d}"/"metrics.json")
        # The audit gets a separate oracle. No unbought labels enter the scorer.
        audit=worker.AcquiredOracle(obs["observed_path"],eligible,obs["observed_sha256"])
        assert baseline["membership_key"]==worker.study.membership_key(ref_rows,audit.query(ref_rows))
        cal=ref/f"calibration_{len(history):04d}"
        assert (cal/"training_summary.json").is_file() and (cal/"best.pt").is_file()

        def conditional(p):
            recovered=weight_function(p)
            np.testing.assert_allclose(recovered,original_weights,rtol=.00025,atol=.00015)
            top=np.partition(p,-2,axis=1)[:,-2:]
            return 2*top[:,0]/top.sum(axis=1)

        worker.study.margin_weights=conditional
        weights,replay=worker.evaluate.calibrated_margin(features,normalized,history,known,cfg,cal)
        assert temp==replay["temperature"].item()
        chosen,_=worker.study.query(matrix,history,weights)
        selected=eligible[np.r_[history,chosen]]
        labels=np.r_[known,provider.query(eligible[chosen])]
        folder=ROOT/"fits"/c/f"budget_{budget:04d}"
        score=worker.evaluate.checkpoint(ROOT,folder,plan,task,arrays,selected,labels,
                                        eligible[~np.isin(eligible,selected)],prior)
        worker.study.save_npz(folder/"chosen.npz",prior_global=eligible[history],new_global=eligible[chosen],
                             original_new_global=eligible[original_batch],observed=labels)
        measurements.append(dict(condition=c,budget=budget,seed=0,annotation_sha256=obs["observed_sha256"],
                                 shared_prior_key=worker.study.membership_key(eligible[history],known),
                                 native_reference_key=baseline["membership_key"],candidate_key=score["membership_key"],
                                 batch_overlap=len(np.intersect1d(chosen,original_batch)),
                                 u_mlp=baseline["classifier_accuracy_percent"],candidate_mlp=score["classifier_accuracy_percent"],
                                 u_1nn=baseline["accuracy_1nn_percent"],candidate_1nn=score["accuracy_1nn_percent"]))
        out=ROOT/"fits"/c/"pairs.csv"
        with out.with_suffix(".tmp").open("w",newline="") as f:
            w=csv.DictWriter(f,fieldnames=list(measurements[0]),lineterminator="\n")
            w.writeheader()
            w.writerows(measurements)
        out.with_suffix(".tmp").replace(out)
        print(c,budget,measurements[-1]["candidate_mlp"],flush=True)


if __name__=="__main__":
    cli=argparse.ArgumentParser()
    cli.add_argument("action",choices=["prepare","collect",*map(str,range(10))])
    a=cli.parse_args().action
    native.ROOT=ROOT
    native.METHODS=("conditional_margin",)
    if a=="prepare":
        native.prepare()
    elif a=="collect":
        files=sorted((ROOT/"fits").glob("*/pairs.csv"))
        lines=[row for f in files for row in f.read_text().splitlines()[1:]]
        if lines:
            (ROOT/"pairs.csv").write_text(files[0].read_text().splitlines()[0]+"\n"+"\n".join(lines)+"\n")
        print(len(lines))
    else:
        run(int(a))
