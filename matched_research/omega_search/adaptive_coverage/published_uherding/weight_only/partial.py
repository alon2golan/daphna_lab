"""Publish completed, independently audited native cells while other fits run."""
from study import ROOT, observed_history, worker, write_table
import numpy as np


def export():
    plan=worker.checked_plan(ROOT)
    eligible=np.load(ROOT/"inputs/eligible.npy")
    result=[]
    for t in plan["tasks"]:
        folder=ROOT/"trajectories"/t["id"]
        files=sorted(folder.glob("budget_*/nn_check.json"))
        if not files:
            continue
        rows,y=observed_history(t,plan,eligible)
        for file in files:
            b=int(file.parent.name.split("_")[-1])
            r=worker.source.read(file.parent/"metrics.json")
            key=worker.study.membership_key(rows[:b],y[:b])
            if (r["annotation_budget"],r["id"],r["membership_key"],r["full_test_count"])!=(b,t["id"],key,10000):
                raise ValueError("Incompatible partial native record")
            audit=worker.source.read(file)
            np.testing.assert_allclose(audit["native_accuracy"],r["accuracy_1nn_percent"],atol=1e-8,rtol=0)
            result.append(dict(condition=t["condition"],method=t["method"],budget=b,seed=plan["seed"],
                               mlp=r["classifier_accuracy_percent"],one_nn=r["accuracy_1nn_percent"],membership_key=key,
                               annotation_sha256=plan["noises"][t["condition"]]["observed_sha256"]))
    if result:
        write_table(ROOT/"partial_native.csv",result)
    print(len(result),"audited native scores so far")


if __name__=="__main__":
    export()
