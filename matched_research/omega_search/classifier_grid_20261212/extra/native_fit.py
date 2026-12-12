"""Same native 300-epoch classifier as split_20261208, on the calibrated order."""
import csv
import sys

import numpy as np
from readouts import HERE, BUDGETS, archive, write

JOBS=("clean","cifar100n","sym20","sym30","sym40","sym50","asym20","asym30","asym40","asym50")


def fit(bank,case,output=HERE,budgets=BUDGETS):
    t,membership,src,_,eligible,ann,observed,_=archive(bank)
    from native import worker
    from snapshot_io import use_copied_inputs
    out=output/bank
    calibration=t.read(out/"calibration.json")
    assert calibration["order_sha256"]==t.sha(out/"pc_calibrated.npz")
    if calibration["radius"]==.65:
        print(bank,"PC is identical to the archived fixed-radius parent",flush=True)
        return
    root=out/"evaluation"
    root.mkdir(exist_ok=True)
    try:
        (root/"inputs").symlink_to(src/"inputs",target_is_directory=True)
    except FileExistsError:
        pass
    assert (root/"inputs").resolve()==(src/"inputs").resolve()
    use_copied_inputs(worker.evaluate.inputs)
    plan=worker.checked_plan(src)
    arrays,orig_eligible,cfg=worker.load_data(src,plan)
    np.testing.assert_array_equal(orig_eligible,eligible)
    assert cfg.OPTIM.MAX_EPOCH==300 and cfg.RNG_SEED==0
    noise=plan["noises"][case]
    assert noise["observed_sha256"]==ann[case][1]
    with np.load(out/"pc_calibrated.npz") as f:
        ids,rows=f["local"],f["rows"]
    assert len(np.unique(ids))==len(ids)==2000
    np.testing.assert_array_equal(eligible[ids],rows)
    labels=worker.AcquiredOracle(noise["observed_path"],eligible,noise["observed_sha256"]).query(rows)
    np.testing.assert_array_equal(labels,observed[case][ids])
    task=dict(id=case+"_pc_calibrated",method="pc_calibrated",condition=case,
              noise_type=noise["type"],noise_rate=noise["requested_rate"])
    folder=root/"trajectories"/task["id"]
    folder.mkdir(parents=True,exist_ok=True)
    target=out/"native"/(case+".csv")
    target.parent.mkdir(exist_ok=True)
    done={}
    if target.is_file():
        with target.open() as f:
            done={int(r["budget"]):r for r in csv.DictReader(f)}
    for b in budgets:
        chosen,y=rows[:b],labels[:b]
        key=worker.study.membership_key(chosen,y)
        assert key==membership(chosen,y)
        if b in done:
            assert done[b]["membership_key"]==key and done[b]["annotation_sha256"]==ann[case][1]
            continue
        with worker.lock(root/"fit_locks"/(key+".lock")):
            score=worker.evaluate.checkpoint(root,folder/f"budget_{b:04d}",plan,task,arrays,chosen,y,
                eligible[~np.isin(eligible,chosen)],{})
        assert score["membership_key"]==key and score["full_test_count"]==10000
        done[b]=dict(condition=case,method="pc_calibrated",budget=b,seed=0,annotation_sha256=ann[case][1],
            membership_key=key,mlp=score["classifier_accuracy_percent"],one_nn=score["accuracy_1nn_percent"])
        write(target,[done[k] for k in sorted(done)])
        print(bank,case,b,done[b]["mlp"],flush=True)


if __name__=="__main__":
    fit(sys.argv[1],JOBS[int(sys.argv[2])])
