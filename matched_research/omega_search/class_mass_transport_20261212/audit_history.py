"""Replay the archived parent at every historical input, on its original SimCLR GPU node."""
import json
import os
from pathlib import Path
import sys

import numpy as np
import torch

from run_mass import CASES,P,ROOT,Continuation,native_posterior,previous,raw_state,t,use_copied_inputs,worker


def gain(state,row,w):
    ix,value=state.entries(row)
    return (np.maximum(np.subtract(value,state.coverage[ix],dtype=np.float64),0)*w[ix]).sum()


def main(bank,case):
    assert bank=='simclr'
    t.CASES=CASES
    _,src,view,eligible,ann,obs,_=t.archive(bank)
    use_copied_inputs(worker.evaluate.inputs)
    cfg=worker.load_data(src,worker.checked_plan(src))[2]
    raw=np.load(view/'train_features.npy',mmap_mode='r');unit=worker.a.unit_features(raw)
    source=src/'geometry/cache';state=Continuation(source)
    archive,probe=previous(bank,src,case,eligible)
    model=native_posterior(worker.evaluate)
    audits=[]
    for b in range(100,1400,100):
        past=archive[:b];future=archive[b:b+100]
        assert (probe(b)/'best.pt').is_file() and (probe(b)/'training_summary.json').is_file()
        _,w,info=model(raw,unit,past,obs[case][past],cfg,probe(b))
        actual,_=raw_state(state).query(w)
        diff=np.flatnonzero(actual!=future)
        detail={}
        if len(diff):
            step=int(diff[0]); before=raw_state(state)
            for j in future[:step]: before.add(j)
            got,exp=int(actual[step]),int(future[step])
            d1,d2=gain(before,got,w),gain(before,exp,w)
            detail=dict(first_step=step,actual=got,original=exp,actual_gain=d1,original_gain=d2,
                        relative_gap=(d1-d2)/max(d1,1e-30))
        audits.append(dict(budget=b,ordered_matches=int(np.sum(actual==future)),common_members=int(len(np.intersect1d(actual,future))),
            classifier_sha256=t.sha(probe(b)/'best.pt'),temperature=float(info['temperature']),**detail))
        for j in future:state.add(j)
    out=ROOT/bank/'audit';out.mkdir(exist_ok=True)
    proof=dict(case=case,annotation_sha256=ann[case][1],hostname=os.uname().nodename,device=torch.cuda.get_device_name(),
        original_slurm_job='32854366_43',original_node='creek-02',ordered_replayed=100+sum(r['ordered_matches'] for r in audits),
        archive_conditioned=True,rounds=audits)
    (out/(case+'.json')).write_text(json.dumps(proof,indent=2)+'\n');print(proof['ordered_replayed'],flush=True)


if __name__=='__main__':main(*sys.argv[1:])
