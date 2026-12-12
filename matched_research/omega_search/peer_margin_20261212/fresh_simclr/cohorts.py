"""Use benchmark truth only after every acquisition to examine graph/model disagreements."""
import json

import numpy as np
import pandas as pd

from peer import CASES, METHODS, DATA, ROOT, CACHE, PeerExperiment, cache_key, hash_array


def run():
    spec=PeerExperiment()
    truth=np.load(DATA/"train_targets.npy")[spec.rows]
    records=[]
    for case in CASES:
        draw,_,observed=spec.cases[case]
        for method in METHODS:
            with np.load(ROOT/"orders"/f"{case}_{method}.npz") as f:
                order=f["local"]
            assert len(order)==1400
            for b in range(100,1400,100):
                history=order[:b]
                key=cache_key(spec.fingerprint,history,observed[history])
                cert=json.loads((ROOT/"rounds"/f"{case}_{method}_{b}.json").read_text())
                with np.load(CACHE/(key+".student.npz")) as f:
                    student,margin=f["student"],1.-f["u"]
                with np.load(CACHE/(key+".peer.npz")) as f:
                    teacher=f["teacher"]
                assert hash_array(student)==cert["student_top_sha256"]
                assert hash_array(teacher)==cert["teacher_top_sha256"]
                masks={"eligible_unlabeled":np.ones(len(truth),bool),"selected_next_100":np.zeros(len(truth),bool)}
                masks["eligible_unlabeled"][history]=False
                masks["selected_next_100"][order[b:b+100]]=True
                correct_s=student==truth
                correct_g=teacher==truth
                for scope,mask in masks.items():
                    for disagreement in (False,True):
                        keep=mask & ((student!=teacher)==disagreement)
                        if keep.any():
                            records.append(dict(condition=case,draw=draw,method=method,input_labels=b,scope=scope,
                                disagreement=disagreement,count=int(keep.sum()),mean_margin=margin[keep].mean(),
                                student_correct=int(np.sum(keep & correct_s)),peer_correct=int(np.sum(keep & correct_g)),
                                neither_correct=int(np.sum(keep & ~correct_s & ~correct_g))))
    pd.DataFrame(records).to_csv(ROOT/"retrospective_cohorts.csv",index=False,float_format="%.8f")


if __name__=="__main__":
    run()
